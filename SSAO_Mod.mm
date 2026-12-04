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
static GLuint depthTex = 0;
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

// --- FRAGMENT SHADER (SSAO Post-Processing) ---
const char* fsSource = R"(
    precision highp float;
    varying vec2 v_uv;
    uniform sampler2D u_colorTex;
    uniform sampler2D u_depthTex;
    uniform float u_intensity;
    uniform float u_radius;
    uniform vec2 u_res;

    float getLinearDepth(vec2 uv) {
        float z = texture2D(u_depthTex, uv).r;
        float n = 0.1;
        float f = 1000.0;
        return (2.0 * n) / (f + n - z * (f - n));
    }

    void main() {
        vec4 color = texture2D(u_colorTex, v_uv);
        float depth = getLinearDepth(v_uv);
        
        if (depth >= 0.98) {
            gl_FragColor = color;
            return;
        }

        float ao = 0.0;
        vec2 texel = 1.0 / u_res;
        vec2 dirs[8];
        dirs[0] = vec2(-1.0, -1.0); dirs[1] = vec2(1.0, -1.0);
        dirs[2] = vec2(-1.0,  1.0); dirs[3] = vec2(1.0,  1.0);
        dirs[4] = vec2(-1.0,  0.0); dirs[5] = vec2(1.0,  0.0);
        dirs[6] = vec2( 0.0, -1.0); dirs[7] = vec2(0.0,  1.0);

        for (int i = 0; i < 8; i++) {
            vec2 offset = dirs[i] * texel * (u_radius * 12.0);
            float sampleDepth = getLinearDepth(v_uv + offset);
            float diff = depth - sampleDepth;
            if (diff > 0.0004 && diff < 0.04) {
                ao += 1.0;
            }
        }

        ao = (ao / 8.0) * u_intensity;
        vec3 finalRGB = color.rgb * (1.0 - clamp(ao, 0.0, 0.85));
        gl_FragColor = vec4(finalRGB, color.a);
    }
)";

GLuint CompileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    return s;
}

void SetupGraphics(int w, int h) {
    if (ssaoProgram == 0) {
        GLuint vs = CompileShader(GL_VERTEX_SHADER, vsSource);
        GLuint fs = CompileShader(GL_FRAGMENT_SHADER, fsSource);
        ssaoProgram = glCreateProgram();
        glAttachShader(ssaoProgram, vs);
        glAttachShader(ssaoProgram, fs);
        glLinkProgram(ssaoProgram);

        // Fullscreen Quad (X, Y, U, V)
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
    }
}

// --- EXPORT UNTUK LUA FFI ---
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled) { g_ssaoEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val) { g_ssaoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val) { g_ssaoRadius = val; }
}

// --- METHOD SWIZZLING (PENGGANTI CYDIA SUBSTRATE UNTUK NON-JB) ---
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
        GLint viewport[4];
        glGetIntegerv(GL_VIEWPORT, viewport);
        int w = viewport[2];
        int h = viewport[3];

        if (w > 0 && h > 0) {
            SetupGraphics(w, h);

            // Salin frame layar saat ini ke tekstur
            glBindTexture(GL_TEXTURE_2D, screenTex);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);

            glUseProgram(ssaoProgram);
            glUniform1f(glGetUniformLocation(ssaoProgram, "u_intensity"), g_ssaoIntensity);
            glUniform1f(glGetUniformLocation(ssaoProgram, "u_radius"), g_ssaoRadius);
            glUniform2f(glGetUniformLocation(ssaoProgram, "u_res"), (float)w, (float)h);

            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, screenTex);
            glUniform1i(glGetUniformLocation(ssaoProgram, "u_colorTex"), 0);

            // Render Quad ke layar
            glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
            GLint posLoc = glGetAttribLocation(ssaoProgram, "a_pos");
            GLint uvLoc = glGetAttribLocation(ssaoProgram, "a_uv");
            glEnableVertexAttribArray(posLoc);
            glEnableVertexAttribArray(uvLoc);
            glVertexAttribPointer(posLoc, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void*)0);
            glVertexAttribPointer(uvLoc, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void*)(2 * sizeof(GLfloat)));

            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
    }
    // Panggil fungsi asli
    return [self ssao_presentRenderbuffer:target];
}

@end
