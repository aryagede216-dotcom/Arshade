#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <objc/runtime.h>
#import <OpenGLES/ES3/gl.h>
#import <OpenGLES/ES3/glext.h>

// Variabel Global untuk kontrol dari Lua
static float g_ssaoIntensity = 1.5f;
static float g_ssaoRadius = 1.0f;
static bool g_ssaoEnabled = true;

static GLuint ssaoProgram = 0;
static GLuint quadVBO = 0;
static GLuint screenTex = 0;
static GLuint ssaoFBO = 0;
static int screenWidth = 0;
static int screenHeight = 0;

// --- VERTEX SHADER ---
const char* vsSource = R"(
    attribute vec2 a_pos;
    attribute vec2 a_uv;
    varying vec2 v_uv;
    void main() {
        gl_Position = vec4(a_pos, 0.0, 1.0);
        v_uv = a_uv;
    }
)";

// --- FRAGMENT SHADER (16-Sample Poisson Multi-Scale SSAO & Contact Shadow) ---
const char* fsSource = R"(
    precision highp float;
    varying vec2 v_uv;
    uniform sampler2D u_colorTex;
    uniform float u_intensity;
    uniform float u_radius;
    uniform vec2 u_res;

    float getLuma(vec3 c) {
        return dot(c, vec3(0.299, 0.587, 0.114));
    }

    void main() {
        vec4 baseColor = texture2D(u_colorTex, v_uv);
        float centerLuma = getLuma(baseColor.rgb);
        vec2 texel = 1.0 / u_res;

        // 1. Deteksi tepi tajam HUD/Teks UI (1 piksel) agar tulisan chat & radar tetap bersih
        float nL = getLuma(texture2D(u_colorTex, v_uv + vec2(-texel.x, 0.0)).rgb);
        float nR = getLuma(texture2D(u_colorTex, v_uv + vec2( texel.x, 0.0)).rgb);
        float nD = getLuma(texture2D(u_colorTex, v_uv + vec2(0.0, -texel.y)).rgb);
        float nU = getLuma(texture2D(u_colorTex, v_uv + vec2(0.0,  texel.y)).rgb);
        float maxEdge = max(max(abs(nL - centerLuma), abs(nR - centerLuma)),
                            max(abs(nD - centerLuma), abs(nU - centerLuma)));
        if (maxEdge > 0.55) {
            gl_FragColor = baseColor;
            return;
        }

        // 2. Perlindungan area langit bagian atas
        if (centerLuma > 0.65 && baseColor.b > baseColor.r * 1.08 && v_uv.y > 0.52) {
            gl_FragColor = baseColor;
            return;
        }

        // 3. 16 titik sampling Poisson Disk (mencegah pola garis/kotak)
        vec2 poisson[16];
        poisson[0]  = vec2(-0.326, -0.406);
        poisson[1]  = vec2(-0.840, -0.074);
        poisson[2]  = vec2(-0.696,  0.457);
        poisson[3]  = vec2(-0.203,  0.621);
        poisson[4]  = vec2( 0.962, -0.195);
        poisson[5]  = vec2( 0.473, -0.480);
        poisson[6]  = vec2( 0.519,  0.767);
        poisson[7]  = vec2( 0.185, -0.893);
        poisson[8]  = vec2( 0.507,  0.064);
        poisson[9]  = vec2( 0.896,  0.412);
        poisson[10] = vec2(-0.322, -0.933);
        poisson[11] = vec2(-0.792, -0.598);
        poisson[12] = vec2(-0.150,  0.180);
        poisson[13] = vec2( 0.210, -0.140);
        poisson[14] = vec2(-0.240, -0.190);
        poisson[15] = vec2( 0.170,  0.230);

        float microAO = 0.0;
        float macroAO = 0.0;
        float baseRadius = max(3.0, u_radius * 22.0);

        for (int i = 0; i < 16; i++) {
            // Skala dekat (celah baju, trotoar, rumput) & skala lebar (bawah mobil, sudut tembok)
            float scale = (i >= 12) ? (baseRadius * 0.28) : baseRadius;
            vec2 sampleUV = clamp(v_uv + poisson[i] * texel * scale, vec2(0.002), vec2(0.998));
            float sampleLuma = getLuma(texture2D(u_colorTex, sampleUV).rgb);

            // Jika area sekitar lebih terang dari titik ini, berarti titik ini berada di dalam cekungan/sudut
            float diff = sampleLuma - centerLuma;
            if (diff > 0.005) {
                float weight = clamp(diff * 3.2, 0.0, 1.0) * (1.0 - smoothstep(0.35, 0.70, diff));
                if (i >= 12) {
                    microAO += weight;
                } else {
                    macroAO += weight;
                }
            }
        }

        microAO = (microAO / 4.0);
        macroAO = (macroAO / 12.0);

        // Gabungkan bayangan celah tajam + bayangan kontak lembut
        float totalAO = (microAO * 0.45 + macroAO * 0.75) * u_intensity;

        // Kurangi intensitas pada objek jauh di horizon atas
        float horizonFade = 1.0 - smoothstep(0.45, 0.88, v_uv.y);
        totalAO *= mix(0.35, 1.0, horizonFade);

        // Terapkan bayangan ambient dengan sedikit kompensasi kontras agar warna tetap hidup
        float occlusion = clamp(totalAO, 0.0, 0.78);
        vec3 shaded = baseColor.rgb * (1.0 - occlusion);
        shaded = mix(shaded, shaded * vec3(0.94, 0.96, 1.02), occlusion * 0.5);

        gl_FragColor = vec4(shaded, baseColor.a);
    }
)";

static GLuint CompileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        glDeleteShader(s);
        return 0;
    }
    return s;
}

static bool SetupGraphics(int w, int h) {
    if (ssaoProgram == 0) {
        GLuint vs = CompileShader(GL_VERTEX_SHADER, vsSource);
        GLuint fs = CompileShader(GL_FRAGMENT_SHADER, fsSource);
        if (!vs || !fs) return false;

        ssaoProgram = glCreateProgram();
        glAttachShader(ssaoProgram, vs);
        glAttachShader(ssaoProgram, fs);
        glLinkProgram(ssaoProgram);

        GLint linked = 0;
        glGetProgramiv(ssaoProgram, GL_LINK_STATUS, &linked);
        if (!linked) {
            glDeleteProgram(ssaoProgram);
            ssaoProgram = 0;
            return false;
        }

        GLfloat quadVertices[] = {
            -1.0f,  1.0f,  0.0f, 1.0f,
            -1.0f, -1.0f,  0.0f, 0.0f,
             1.0f, -1.0f,  1.0f, 0.0f,
            -1.0f,  1.0f,  0.0f, 1.0f,
             1.0f, -1.0f,  1.0f, 0.0f,
             1.0f,  1.0f,  1.0f, 1.0f
        };
        glGenBuffers(1, &quadVBO);
        glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), quadVertices, GL_STATIC_DRAW);
    }

    if (ssaoFBO == 0) {
        glGenFramebuffers(1, &ssaoFBO);
    }

    if (screenWidth != w || screenHeight != h) {
        screenWidth = w;
        screenHeight = h;

        if (screenTex) glDeleteTextures(1, &screenTex);
        glGenTextures(1, &screenTex);
        glBindTexture(GL_TEXTURE_2D, screenTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    return true;
}

// --- EXPORT UNTUK LUA FFI ---
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled) { g_ssaoEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val) { g_ssaoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val) { g_ssaoRadius = val; }
}

// --- METHOD SWIZZLING ---
@implementation EAGLContext (SSAO_Hook)

+ (void)load {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        Class cls = [self class];
        SEL origSel = @selector(presentRenderbuffer:);
        SEL swizSel = @selector(ssao_presentRenderbuffer:);

        Method origMethod = class_getInstanceMethod(cls, origSel);
        Method swizMethod = class_getInstanceMethod(cls, swizSel);
        method_exchangeImplementations(origMethod, swizMethod);
    });
}

- (BOOL)ssao_presentRenderbuffer:(NSUInteger)target {
    if (g_ssaoEnabled) {
        // Ambil Renderbuffer layar yang sedang terikat saat ini
        GLint currentRB = 0;
        glGetIntegerv(GL_RENDERBUFFER_BINDING, &currentRB);

        GLint w = 0, h = 0;
        if (currentRB != 0) {
            glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_WIDTH, &w);
            glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_HEIGHT, &h);
        }

        if (currentRB != 0 && w > 0 && h > 0) {
            // Simpan seluruh state OpenGL ES 3.0
            GLint prevFBO = 0, prevProgram = 0, prevTex = 0, prevActiveTex = 0, prevArrayBuf = 0, prevVAO = 0;
            GLint prevViewport[4];
            glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prevFBO);
            glGetIntegerv(GL_CURRENT_PROGRAM, &prevProgram);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
            glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
            glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevArrayBuf);
            glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVAO);
            glGetIntegerv(GL_VIEWPORT, prevViewport);

            GLboolean wasScissor = glIsEnabled(GL_SCISSOR_TEST);
            GLboolean wasDepth   = glIsEnabled(GL_DEPTH_TEST);
            GLboolean wasBlend   = glIsEnabled(GL_BLEND);
            GLboolean wasCull    = glIsEnabled(GL_CULL_FACE);

            glDisable(GL_SCISSOR_TEST);
            glDisable(GL_DEPTH_TEST);
            glDisable(GL_BLEND);
            glDisable(GL_CULL_FACE);
            glBindVertexArray(0);
            glViewport(0, 0, w, h);

            if (SetupGraphics(w, h)) {
                // Ikat FBO khusus kita langsung ke Renderbuffer layar (currentRB)
                glBindFramebuffer(GL_FRAMEBUFFER, ssaoFBO);
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, currentRB);

                if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
                    // Salin gambar layar saat ini ke tekstur
                    glActiveTexture(GL_TEXTURE0);
                    glBindTexture(GL_TEXTURE_2D, screenTex);
                    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);

                    glUseProgram(ssaoProgram);
                    glUniform1f(glGetUniformLocation(ssaoProgram, "u_intensity"), g_ssaoIntensity);
                    glUniform1f(glGetUniformLocation(ssaoProgram, "u_radius"), g_ssaoRadius);
                    glUniform2f(glGetUniformLocation(ssaoProgram, "u_res"), (float)w, (float)h);
                    glUniform1i(glGetUniformLocation(ssaoProgram, "u_colorTex"), 0);

                    glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
                    GLint posLoc = glGetAttribLocation(ssaoProgram, "a_pos");
                    GLint uvLoc  = glGetAttribLocation(ssaoProgram, "a_uv");
                    glEnableVertexAttribArray(posLoc);
                    glEnableVertexAttribArray(uvLoc);
                    glVertexAttribPointer(posLoc, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void*)0);
                    glVertexAttribPointer(uvLoc,  2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void*)(2 * sizeof(GLfloat)));

                    // Gambar hasil SSAO langsung ke Renderbuffer layar
                    glDrawArrays(GL_TRIANGLES, 0, 6);

                    glDisableVertexAttribArray(posLoc);
                    glDisableVertexAttribArray(uvLoc);
                }
            }

            // Kembalikan state OpenGL semula
            glBindFramebuffer(GL_FRAMEBUFFER, prevFBO);
            glBindVertexArray(prevVAO);
            glUseProgram(prevProgram);
            glBindBuffer(GL_ARRAY_BUFFER, prevArrayBuf);
            glActiveTexture(prevActiveTex);
            glBindTexture(GL_TEXTURE_2D, prevTex);
            glViewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);

            if (wasScissor) glEnable(GL_SCISSOR_TEST);
            if (wasDepth)   glEnable(GL_DEPTH_TEST);
            if (wasBlend)   glEnable(GL_BLEND);
            if (wasCull)    glEnable(GL_CULL_FACE);
        }
    }
    return [self ssao_presentRenderbuffer:target];
}

@end
