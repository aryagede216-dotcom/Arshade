#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <objc/runtime.h>
#import <OpenGLES/ES2/gl.h>
#import <OpenGLES/ES2/glext.h>

// Variabel Global untuk kontrol dari Lua
static float g_ssaoIntensity = 1.2f;
static float g_ssaoRadius = 0.5f;
static bool g_ssaoEnabled = true;

static GLuint ssaoProgram = 0;
static GLuint quadVBO = 0;
static GLuint screenTex = 0;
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

// --- FRAGMENT SHADER (Screen-Space Normal & Cavity SSAO) ---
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

        // Perlindungan area langit agar tidak muncul bayangan kotor
        bool isSky = (centerLuma > 0.62 && baseColor.b > baseColor.r * 1.05 && v_uv.y > 0.45);
        if (isSky) {
            gl_FragColor = baseColor;
            return;
        }

        // Rekonstruksi normal permukaan dari gradien luminansi sekitar
        float lL = getLuma(texture2D(u_colorTex, v_uv - vec2(texel.x, 0.0)).rgb);
        float lR = getLuma(texture2D(u_colorTex, v_uv + vec2(texel.x, 0.0)).rgb);
        float lD = getLuma(texture2D(u_colorTex, v_uv - vec2(0.0, texel.y)).rgb);
        float lU = getLuma(texture2D(u_colorTex, v_uv + vec2(0.0, texel.y)).rgb);
        vec3 normal = normalize(vec3((lL - lR) * 4.0, (lD - lU) * 4.0, 1.0));

        // 12 titik sampling melingkar (inner + outer ring)
        vec2 dirs[12];
        dirs[0]  = vec2(-0.707, -0.707); dirs[1]  = vec2( 0.707, -0.707);
        dirs[2]  = vec2(-0.707,  0.707); dirs[3]  = vec2( 0.707,  0.707);
        dirs[4]  = vec2(-1.000,  0.000); dirs[5]  = vec2( 1.000,  0.000);
        dirs[6]  = vec2( 0.000, -1.000); dirs[7]  = vec2( 0.000,  1.000);
        dirs[8]  = vec2(-0.382, -0.923); dirs[9]  = vec2( 0.923, -0.382);
        dirs[10] = vec2(-0.923,  0.382); dirs[11] = vec2( 0.382,  0.923);

        float ao = 0.0;
        float maxRadius = max(2.0, u_radius * 18.0);

        for (int i = 0; i < 12; i++) {
            float ringScale = (i < 4) ? 0.45 : 1.0;
            vec2 offset = dirs[i] * texel * maxRadius * ringScale;
            vec2 sampleUV = clamp(v_uv + offset, vec2(0.001), vec2(0.999));
            
            vec3 sampleColor = texture2D(u_colorTex, sampleUV).rgb;
            float sampleLuma = getLuma(sampleColor);
            
            // Hitung cekungan/oklusi saat area sekitar lebih tinggi/terang dari titik tengah
            float diff = sampleLuma - centerLuma;
            if (diff > 0.008 && diff < 0.35) {
                vec3 sampleDir = normalize(vec3(dirs[i] * ringScale, diff * 3.0));
                float nDotS = max(0.0, dot(normal, sampleDir));
                float falloff = 1.0 - smoothstep(0.15, 0.35, diff);
                ao += nDotS * falloff;
            }
        }

        ao = (ao / 12.0) * u_intensity * 1.45;
        // Kurangi sedikit pada jarak pandang jauh (bagian atas horizon)
        float distFade = 1.0 - smoothstep(0.45, 0.85, v_uv.y);
        ao *= mix(0.45, 1.0, distFade);

        float shadowFactor = 1.0 - clamp(ao, 0.0, 0.82);
        vec3 finalRGB = baseColor.rgb * shadowFactor;

        gl_FragColor = vec4(finalRGB, baseColor.a);
    }
)";

static GLuint CompileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    return s;
}

static void SetupGraphics(int w, int h) {
    if (ssaoProgram == 0) {
        GLuint vs = CompileShader(GL_VERTEX_SHADER, vsSource);
        GLuint fs = CompileShader(GL_FRAGMENT_SHADER, fsSource);
        ssaoProgram = glCreateProgram();
        glAttachShader(ssaoProgram, vs);
        glAttachShader(ssaoProgram, fs);
        glLinkProgram(ssaoProgram);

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
        GLint w = 0, h = 0;
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_WIDTH, &w);
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_HEIGHT, &h);

        if (w <= 0 || h <= 0) {
            GLint vp[4];
            glGetIntegerv(GL_VIEWPORT, vp);
            w = vp[2];
            h = vp[3];
        }

        if (w > 0 && h > 0) {
            // Simpan state OpenGL game & ImGui agar tidak bentrok
            GLint prevProgram = 0, prevTex = 0, prevActiveTex = 0, prevArrayBuf = 0;
            GLint prevViewport[4];
            glGetIntegerv(GL_CURRENT_PROGRAM, &prevProgram);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
            glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
            glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevArrayBuf);
            glGetIntegerv(GL_VIEWPORT, prevViewport);

            GLboolean wasScissor = glIsEnabled(GL_SCISSOR_TEST);
            GLboolean wasDepth   = glIsEnabled(GL_DEPTH_TEST);
            GLboolean wasBlend   = glIsEnabled(GL_BLEND);
            GLboolean wasCull    = glIsEnabled(GL_CULL_FACE);

            glDisable(GL_SCISSOR_TEST);
            glDisable(GL_DEPTH_TEST);
            glDisable(GL_BLEND);
            glDisable(GL_CULL_FACE);
            glViewport(0, 0, w, h);

            SetupGraphics(w, h);

            // Salin frame layar saat ini ke tekstur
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

            glDrawArrays(GL_TRIANGLES, 0, 6);

            glDisableVertexAttribArray(posLoc);
            glDisableVertexAttribArray(uvLoc);

            // Kembalikan seluruh state OpenGL semula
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
