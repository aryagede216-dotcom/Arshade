#import <Foundation/Foundation.h>
#import <OpenGLES/EAGL.h>
#import <OpenGLES/ES2/gl.h>
#import <OpenGLES/ES2/glext.h>
#import <objc/runtime.h>
#import <dlfcn.h>

static GLuint gProgram = 0;
static GLuint gScreenTex = 0;
static GLuint gVBO = 0;
static GLint gTexWidth = 0;
static GLint gTexHeight = 0;

// Variabel kontrol yang terhubung ke Lua FFI
static bool  gAMLEnabled  = false;
static float gAMLVibrance = 0.65f;
static float gAMLBloom    = 0.45f;
static float gAMLContrast = 1.16f;
static float gAMLSharpen  = 0.35f;
static float gAMLWarmth   = 0.40f;

static bool  gOverlayActive = false;
static float gOverlayX = 0.0f, gOverlayY = 0.0f, gOverlayW = 0.0f, gOverlayH = 0.0f;

typedef void (*PFN_glBindVertexArrayOES)(GLuint array);
static PFN_glBindVertexArrayOES pfnBindVertexArrayOES = NULL;

extern "C" {
    __attribute__((visibility("default"))) void SetAMLEnabled(bool enabled) {
        gAMLEnabled = enabled;
    }
    __attribute__((visibility("default"))) void SetAMLVibrance(float v) {
        gAMLVibrance = v;
    }
    __attribute__((visibility("default"))) void SetAMLBloom(float v) {
        gAMLBloom = v;
    }
    __attribute__((visibility("default"))) void SetAMLContrast(float v) {
        gAMLContrast = v;
    }
    __attribute__((visibility("default"))) void SetAMLSharpen(float v) {
        gAMLSharpen = v;
    }
    __attribute__((visibility("default"))) void SetAMLWarmth(float v) {
        gAMLWarmth = v;
    }
    __attribute__((visibility("default"))) void SetAMLOverlayRect(bool active, float x, float y, float w, float h) {
        gOverlayActive = active;
        gOverlayX = x;
        gOverlayY = y;
        gOverlayW = w;
        gOverlayH = h;
    }
}

static const char *kVertexShader = R"(
attribute vec2 aPos;
attribute vec2 aUV;
varying vec2 vUV;
void main() {
    vUV = aUV;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)";

static const char *kFragmentShader = R"(
precision highp float;
uniform sampler2D uScreenTex;
uniform vec2 uTexelSize;
uniform float uVibrance;
uniform float uBloom;
uniform float uContrast;
uniform float uSharpen;
uniform float uWarmth;
uniform vec4 uOverlayRect;
uniform float uOverlayActive;
varying vec2 vUV;

vec3 sampleBloom(vec2 uv, vec2 texel, float strength) {
    if (strength <= 0.001) return vec3(0.0);
    vec3 sum = vec3(0.0);
    float spread = 3.5;
    vec2 offsets[8];
    offsets[0] = vec2(-1.0, -1.0) * texel * spread;
    offsets[1] = vec2( 0.0, -1.0) * texel * spread;
    offsets[2] = vec2( 1.0, -1.0) * texel * spread;
    offsets[3] = vec2(-1.0,  0.0) * texel * spread;
    offsets[4] = vec2( 1.0,  0.0) * texel * spread;
    offsets[5] = vec2(-1.0,  1.0) * texel * spread;
    offsets[6] = vec2( 0.0,  1.0) * texel * spread;
    offsets[7] = vec2( 1.0,  1.0) * texel * spread;

    for (int i = 0; i < 8; i++) {
        vec3 c = texture2D(uScreenTex, clamp(uv + offsets[i], 0.001, 0.999)).rgb;
        float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
        float weight = smoothstep(0.50, 0.92, luma);
        sum += c * weight;
    }
    return (sum / 8.0) * strength;
}

vec3 applySharpen(vec3 center, vec2 uv, vec2 texel, float amount) {
    if (amount <= 0.001) return center;
    vec3 n = texture2D(uScreenTex, uv + vec2(0.0, -texel.y)).rgb;
    vec3 s = texture2D(uScreenTex, uv + vec2(0.0,  texel.y)).rgb;
    vec3 e = texture2D(uScreenTex, uv + vec2( texel.x, 0.0)).rgb;
    vec3 w = texture2D(uScreenTex, uv + vec2(-texel.x, 0.0)).rgb;
    vec3 blur = (n + s + e + w) * 0.25;
    return center + (center - blur) * amount;
}

vec3 applyVibrance(vec3 color, float vib) {
    float luma = dot(color, vec3(0.299, 0.587, 0.114));
    float maxColor = max(color.r, max(color.g, color.b));
    float minColor = min(color.r, min(color.g, color.b));
    float sat = maxColor - minColor;
    return mix(vec3(luma), color, 1.0 + (vib * (1.0 - sat)));
}

void main() {
    vec3 baseColor = texture2D(uScreenTex, vUV).rgb;

    // Jangan ubah warna area jendela menu ImGui agar tetap jernih dibaca
    if (uOverlayActive > 0.5) {
        if (vUV.x >= uOverlayRect.x && vUV.x <= (uOverlayRect.x + uOverlayRect.z) &&
            vUV.y >= uOverlayRect.y && vUV.y <= (uOverlayRect.y + uOverlayRect.w)) {
            gl_FragColor = vec4(baseColor, 1.0);
            return;
        }
    }

    // 1. Sharpening tekstur jalan & bangunan
    vec3 color = applySharpen(baseColor, vUV, uTexelSize, uSharpen);

    // 2. Radiosity / Sky Bloom ala AML
    color += sampleBloom(vUV, uTexelSize, uBloom);

    // 3. Vibrance ala Colorcycle
    color = applyVibrance(color, uVibrance);

    // 4. Filmic Contrast
    color = (color - 0.5) * uContrast + 0.5;

    // 5. SkyGfx Sun Warmth & Sky Tint
    color.r *= (1.0 + uWarmth * 0.14);
    color.g *= (1.0 + uWarmth * 0.04);
    color.b *= (1.0 - uWarmth * 0.05);

    gl_FragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
)";

static GLuint compileShader(GLenum type, const char *src) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, NULL);
    glCompileShader(shader);
    GLint compiled = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (!compiled) {
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

static void initPipelineIfNeeded(GLint width, GLint height) {
    if (!pfnBindVertexArrayOES) {
        pfnBindVertexArrayOES = (PFN_glBindVertexArrayOES)dlsym(RTLD_DEFAULT, "glBindVertexArrayOES");
    }

    if (gProgram == 0) {
        GLuint vs = compileShader(GL_VERTEX_SHADER, kVertexShader);
        GLuint fs = compileShader(GL_FRAGMENT_SHADER, kFragmentShader);
        if (vs && fs) {
            gProgram = glCreateProgram();
            glAttachShader(gProgram, vs);
            glAttachShader(gProgram, fs);
            glBindAttribLocation(gProgram, 0, "aPos");
            glBindAttribLocation(gProgram, 1, "aUV");
            glLinkProgram(gProgram);
        }
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
    }

    if (gVBO == 0) {
        const GLfloat quadVertices[] = {
            -1.0f, -1.0f, 0.0f, 0.0f,
             1.0f, -1.0f, 1.0f, 0.0f,
            -1.0f,  1.0f, 0.0f, 1.0f,
             1.0f,  1.0f, 1.0f, 1.0f,
        };
        glGenBuffers(1, &gVBO);
        glBindBuffer(GL_ARRAY_BUFFER, gVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), quadVertices, GL_STATIC_DRAW);
    }

    if (gScreenTex == 0 || gTexWidth != width || gTexHeight != height) {
        if (gScreenTex != 0) glDeleteTextures(1, &gScreenTex);
        glGenTextures(1, &gScreenTex);
        glBindTexture(GL_TEXTURE_2D, gScreenTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        gTexWidth = width;
        gTexHeight = height;
    }
}

@interface EAGLContext (AMLGraphicsHook)
- (BOOL)aml_presentRenderbuffer:(NSUInteger)target;
@end

@implementation EAGLContext (AMLGraphicsHook)

- (BOOL)aml_presentRenderbuffer:(NSUInteger)target {
    if (gAMLEnabled) {
        [EAGLContext setCurrentContext:self];

        // Ambil dimensi dari Color Attachment 0 milik Framebuffer yang sedang aktif
        GLint width = 0, height = 0;
        GLint prevRB = 0;
        glGetIntegerv(GL_RENDERBUFFER_BINDING, &prevRB);

        GLint attachType = 0, attachName = 0;
        glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &attachType);
        glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &attachName);

        if (attachType == GL_RENDERBUFFER && attachName != 0) {
            glBindRenderbuffer(GL_RENDERBUFFER, (GLuint)attachName);
            glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_WIDTH, &width);
            glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_HEIGHT, &height);
            glBindRenderbuffer(GL_RENDERBUFFER, (GLuint)prevRB);
        }

        GLint prevViewport[4] = {0};
        glGetIntegerv(GL_VIEWPORT, prevViewport);

        if (width <= 0 || height <= 0) {
            width = prevViewport[2];
            height = prevViewport[3];
        }

        if (width > 0 && height > 0) {
            GLint prevProgram = 0, prevTex = 0, prevActiveTex = 0, prevVBO = 0, prevVAO = 0;
            glGetIntegerv(GL_CURRENT_PROGRAM, &prevProgram);
            glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
            glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevVBO);
            glGetIntegerv(GL_VERTEX_ARRAY_BINDING_OES, &prevVAO);

            GLboolean wasDepthTest = glIsEnabled(GL_DEPTH_TEST);
            GLboolean wasBlend     = glIsEnabled(GL_BLEND);
            GLboolean wasCullFace  = glIsEnabled(GL_CULL_FACE);
            GLboolean wasScissor   = glIsEnabled(GL_SCISSOR_TEST);

            initPipelineIfNeeded(width, height);

            if (gProgram != 0 && gScreenTex != 0 && gVBO != 0) {
                if (pfnBindVertexArrayOES) pfnBindVertexArrayOES(0);

                glViewport(0, 0, width, height);
                glActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, gScreenTex);

                glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, width, height);

                glDisable(GL_DEPTH_TEST);
                glDisable(GL_BLEND);
                glDisable(GL_CULL_FACE);
                glDisable(GL_SCISSOR_TEST);

                glUseProgram(gProgram);
                glUniform1i(glGetUniformLocation(gProgram, "uScreenTex"), 0);
                glUniform2f(glGetUniformLocation(gProgram, "uTexelSize"), 1.0f / (float)width, 1.0f / (float)height);
                glUniform1f(glGetUniformLocation(gProgram, "uVibrance"), gAMLVibrance);
                glUniform1f(glGetUniformLocation(gProgram, "uBloom"), gAMLBloom);
                glUniform1f(glGetUniformLocation(gProgram, "uContrast"), gAMLContrast);
                glUniform1f(glGetUniformLocation(gProgram, "uSharpen"), gAMLSharpen);
                glUniform1f(glGetUniformLocation(gProgram, "uWarmth"), gAMLWarmth);
                glUniform4f(glGetUniformLocation(gProgram, "uOverlayRect"), gOverlayX, gOverlayY, gOverlayW, gOverlayH);
                glUniform1f(glGetUniformLocation(gProgram, "uOverlayActive"), gOverlayActive ? 1.0f : 0.0f);

                glBindBuffer(GL_ARRAY_BUFFER, gVBO);
                glEnableVertexAttribArray(0);
                glEnableVertexAttribArray(1);
                glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void *)0);
                glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void *)(2 * sizeof(GLfloat)));

                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                glDisableVertexAttribArray(1);
            }

            if (pfnBindVertexArrayOES) pfnBindVertexArrayOES(prevVAO);
            glViewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);

            if (wasDepthTest) glEnable(GL_DEPTH_TEST);
            if (wasBlend)     glEnable(GL_BLEND);
            if (wasCullFace)  glEnable(GL_CULL_FACE);
            if (wasScissor)   glEnable(GL_SCISSOR_TEST);

            glBindBuffer(GL_ARRAY_BUFFER, prevVBO);
            glBindTexture(GL_TEXTURE_2D, prevTex);
            glActiveTexture(prevActiveTex);
            glUseProgram(prevProgram);
        }
    }

    return [self aml_presentRenderbuffer:target];
}

@end

__attribute__((constructor))
static void initializeAMLGraphics() {
    Class cls = objc_getClass("EAGLContext");
    if (!cls) return;

    Method origMethod = class_getInstanceMethod(cls, @selector(presentRenderbuffer:));
    Method hookMethod = class_getInstanceMethod(cls, @selector(aml_presentRenderbuffer:));

    if (origMethod && hookMethod) {
        method_exchangeImplementations(origMethod, hookMethod);
    }
}
