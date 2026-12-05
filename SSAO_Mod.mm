#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <objc/runtime.h>
#import <OpenGLES/ES3/gl.h>
#import <OpenGLES/ES3/glext.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#include <sys/mman.h>
#include <unistd.h>
#include <string.h>
#include <stdio.h>

// Variabel Global untuk kontrol dari Lua
static float g_ssaoIntensity = 1.6f;
static float g_ssaoRadius = 1.1f;
static bool g_ssaoEnabled = true;

// Penghitung Diagnostik
static volatile int g_eaglFrames = 0;
static volatile int g_eglFrames = 0;
static volatile int g_metalFrames = 0;
static volatile int g_drawnFrames = 0;
static GLenum g_lastGLError = 0;
static int g_lastW = 0;
static int g_lastH = 0;
static int g_lastSamples = 0;
static char g_rendererStr[128] = "Belum terdeteksi";
static char g_debugBuffer[512] = "";

static GLuint ssaoProgram = 0;
static GLuint quadVBO = 0;
static GLuint screenTex = 0;
static GLuint resolveFBO = 0;
static GLuint customFBO = 0;
static int texWidth = 0;
static int texHeight = 0;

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

// --- FRAGMENT SHADER (Adaptive Multi-Scale SSAO & Contact Shadow) ---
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

        // 1. Lindungi teks chat, radar, dan angka uang agar tetap tajam
        float nL = getLuma(texture2D(u_colorTex, v_uv + vec2(-texel.x, 0.0)).rgb);
        float nR = getLuma(texture2D(u_colorTex, v_uv + vec2( texel.x, 0.0)).rgb);
        float nD = getLuma(texture2D(u_colorTex, v_uv + vec2(0.0, -texel.y)).rgb);
        float nU = getLuma(texture2D(u_colorTex, v_uv + vec2(0.0,  texel.y)).rgb);
        float sharpEdge = max(max(abs(nL - centerLuma), abs(nR - centerLuma)),
                              max(abs(nD - centerLuma), abs(nU - centerLuma)));
        if (sharpEdge > 0.52) {
            gl_FragColor = baseColor;
            return;
        }

        // 2. Lindungi langit atas
        if (centerLuma > 0.62 && v_uv.y > 0.55) {
            gl_FragColor = baseColor;
            return;
        }

        // 3. 16 titik Poisson Disk untuk ambient occlusion halus tanpa pola kotak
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
        poisson[12] = vec2(-0.140,  0.170);
        poisson[13] = vec2( 0.200, -0.130);
        poisson[14] = vec2(-0.220, -0.180);
        poisson[15] = vec2( 0.160,  0.210);

        float microAO = 0.0;
        float macroAO = 0.0;
        float baseRadius = max(4.0, u_radius * 26.0);
        // Normalisasi kontras agar terlihat di aspal gelap maupun tembok terang
        float normFactor = 1.0 / max(centerLuma + 0.12, 0.18);

        for (int i = 0; i < 16; i++) {
            float scale = (i >= 12) ? (baseRadius * 0.25) : baseRadius;
            vec2 sampleUV = clamp(v_uv + poisson[i] * texel * scale, vec2(0.002), vec2(0.998));
            float sampleLuma = getLuma(texture2D(u_colorTex, sampleUV).rgb);

            float diff = (sampleLuma - centerLuma) * normFactor;
            if (diff > 0.02) {
                float w = clamp(diff * 1.4, 0.0, 1.0) * (1.0 - smoothstep(0.65, 1.4, diff));
                if (i >= 12) {
                    microAO += w;
                } else {
                    macroAO += w;
                }
            }
        }

        microAO /= 4.0;
        macroAO /= 12.0;

        float totalAO = (microAO * 0.45 + macroAO * 0.80) * u_intensity;
        float horizonFade = 1.0 - smoothstep(0.45, 0.88, v_uv.y);
        totalAO *= mix(0.4, 1.0, horizonFade);

        float occlusion = clamp(totalAO, 0.0, 0.80);
        vec3 shaded = baseColor.rgb * (1.0 - occlusion);
        // Sedikit rona bayangan dingin (ambient sky occlusion)
        shaded = mix(shaded, shaded * vec3(0.92, 0.95, 1.03), occlusion * 0.45);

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
        const GLubyte* r = glGetString(GL_RENDERER);
        if (r) snprintf(g_rendererStr, sizeof(g_rendererStr), "%s", (const char*)r);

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

    if (resolveFBO == 0) glGenFramebuffers(1, &resolveFBO);
    if (customFBO == 0) glGenFramebuffers(1, &customFBO);

    if (texWidth != w || texHeight != h) {
        texWidth = w;
        texHeight = h;

        if (screenTex) glDeleteTextures(1, &screenTex);
        glGenTextures(1, &screenTex);
        glBindTexture(GL_TEXTURE_2D, screenTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        glBindFramebuffer(GL_FRAMEBUFFER, resolveFBO);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, screenTex, 0);
    }
    return true;
}

static void RenderSSAOPass(bool isEGL) {
    if (!g_ssaoEnabled) return;

    GLint prevDrawFBO = 0, prevReadFBO = 0, currentRB = 0;
    GLint prevProgram = 0, prevTex = 0, prevActiveTex = 0, prevArrayBuf = 0, prevVAO = 0;
    GLint prevViewport[4];
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDrawFBO);
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prevReadFBO);
    glGetIntegerv(GL_RENDERBUFFER_BINDING, &currentRB);
    glGetIntegerv(GL_CURRENT_PROGRAM, &prevProgram);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevArrayBuf);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVAO);
    glGetIntegerv(GL_VIEWPORT, prevViewport);

    GLint w = prevViewport[2];
    GLint h = prevViewport[3];
    if (!isEGL && currentRB != 0) {
        GLint rw = 0, rh = 0;
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_WIDTH, &rw);
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_HEIGHT, &rh);
        if (rw > 0 && rh > 0) { w = rw; h = rh; }
    }

    if (w <= 0 || h <= 0) return;
    g_lastW = w;
    g_lastH = h;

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
        GLuint targetFBO = isEGL ? (GLuint)prevDrawFBO : (GLuint)prevDrawFBO;
        if (!isEGL && currentRB != 0) {
            glBindFramebuffer(GL_FRAMEBUFFER, customFBO);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, currentRB);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
                targetFBO = customFBO;
            }
        }

        glBindFramebuffer(GL_FRAMEBUFFER, targetFBO);
        GLint samples = 0;
        glGetIntegerv(GL_SAMPLES, &samples);
        g_lastSamples = samples;

        // Salin layar ke screenTex (otomatis tangani MSAA jika samples > 0)
        if (samples > 0) {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, targetFBO);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolveFBO);
            glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        } else {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, targetFBO);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, screenTex);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
        }

        // Gambar hasil SSAO kembali ke targetFBO
        glBindFramebuffer(GL_FRAMEBUFFER, targetFBO);
        glUseProgram(ssaoProgram);
        glUniform1f(glGetUniformLocation(ssaoProgram, "u_intensity"), g_ssaoIntensity);
        glUniform1f(glGetUniformLocation(ssaoProgram, "u_radius"), g_ssaoRadius);
        glUniform2f(glGetUniformLocation(ssaoProgram, "u_res"), (float)w, (float)h);
        glUniform1i(glGetUniformLocation(ssaoProgram, "u_colorTex"), 0);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, screenTex);

        glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
        GLint posLoc = glGetAttribLocation(ssaoProgram, "a_pos");
        GLint uvLoc  = glGetAttribLocation(ssaoProgram, "a_uv");
        glEnableVertexAttribArray(posLoc);
        glEnableVertexAttribArray(uvLoc);
        glVertexAttribPointer(posLoc, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void*)0);
        glVertexAttribPointer(uvLoc,  2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void*)(2 * sizeof(GLfloat)));

        glDrawArrays(GL_TRIANGLES, 0, 6);
        g_drawnFrames++;

        glDisableVertexAttribArray(posLoc);
        glDisableVertexAttribArray(uvLoc);
    }

    GLenum err = glGetError();
    if (err != GL_NO_ERROR) g_lastGLError = err;

    // Kembalikan state OpenGL
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, prevDrawFBO);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, prevReadFBO);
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

// --- EXPORT UNTUK LUA FFI ---
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled) { g_ssaoEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val) { g_ssaoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val) { g_ssaoRadius = val; }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer),
                 "EAGL:%d | EGL:%d | Metal:%d | Draw:%d | %dx%d MSAA:%d | Err:0x%X | GPU:%s",
                 g_eaglFrames, g_eglFrames, g_metalFrames, g_drawnFrames,
                 g_lastW, g_lastH, g_lastSamples, g_lastGLError, g_rendererStr);
        return g_debugBuffer;
    }
}

// --- HOOK 1: EAGLContext (OpenGL ES Native iOS) ---
@implementation EAGLContext (SSAO_Hook)
- (BOOL)ssao_presentRenderbuffer:(NSUInteger)target {
    g_eaglFrames++;
    EAGLContext *prevCtx = [EAGLContext currentContext];
    if (prevCtx != self) [EAGLContext setCurrentContext:self];
    RenderSSAOPass(false);
    if (prevCtx != self) [EAGLContext setCurrentContext:prevCtx];
    return [self ssao_presentRenderbuffer:target];
}
@end

// --- HOOK 2: ANGLE / EGL (eglSwapBuffers pada Metal Backend) ---
typedef unsigned int (*eglSwapBuffers_t)(void* dpy, void* surface);
static eglSwapBuffers_t orig_eglSwapBuffers = NULL;

static unsigned int hooked_eglSwapBuffers(void* dpy, void* surface) {
    g_eglFrames++;
    RenderSSAOPass(true);
    if (orig_eglSwapBuffers) {
        return orig_eglSwapBuffers(dpy, surface);
    }
    return 1;
}

static void RebindSymbolInImage(const struct mach_header* mh, intptr_t slide, const char* symbolName, void* replacement) {
    if (!mh || mh->magic != MH_MAGIC_64) return;
    const struct mach_header_64* header = (const struct mach_header_64*)mh;

    struct load_command* cmd = (struct load_command*)((uintptr_t)header + sizeof(struct mach_header_64));
    struct symtab_command* symtab = NULL;
    struct dysymtab_command* dysymtab = NULL;
    struct segment_command_64* linkedit = NULL;

    for (uint32_t i = 0; i < header->ncmds; i++) {
        if (cmd->cmd == LC_SYMTAB) symtab = (struct symtab_command*)cmd;
        else if (cmd->cmd == LC_DYSYMTAB) dysymtab = (struct dysymtab_command*)cmd;
        else if (cmd->cmd == LC_SEGMENT_64) {
            struct segment_command_64* seg = (struct segment_command_64*)cmd;
            if (strcmp(seg->segname, "__LINKEDIT") == 0) linkedit = seg;
        }
        cmd = (struct load_command*)((uintptr_t)cmd + cmd->cmdsize);
    }

    if (!symtab || !dysymtab || !linkedit || dysymtab->nindirectsyms == 0) return;

    uintptr_t linkeditBase = (uintptr_t)slide + linkedit->vmaddr - linkedit->fileoff;
    struct nlist_64* symBase = (struct nlist_64*)(linkeditBase + symtab->symoff);
    char* strBase = (char*)(linkeditBase + symtab->stroff);
    uint32_t* indirectBase = (uint32_t*)(linkeditBase + dysymtab->indirectsymoff);

    cmd = (struct load_command*)((uintptr_t)header + sizeof(struct mach_header_64));
    for (uint32_t i = 0; i < header->ncmds; i++) {
        if (cmd->cmd == LC_SEGMENT_64) {
            struct segment_command_64* seg = (struct segment_command_64*)cmd;
            if (strcmp(seg->segname, "__DATA") == 0 || strcmp(seg->segname, "__DATA_CONST") == 0) {
                struct section_64* sec = (struct section_64*)((uintptr_t)seg + sizeof(struct segment_command_64));
                for (uint32_t j = 0; j < seg->nsects; j++) {
                    uint8_t type = sec[j].flags & SECTION_TYPE;
                    if (type == S_LAZY_SYMBOL_POINTERS || type == S_NON_LAZY_SYMBOL_POINTERS) {
                        uint32_t count = (uint32_t)(sec[j].size / sizeof(void*));
                        void** ptrs = (void**)(sec[j].addr + slide);
                        uint32_t* indirectIndices = indirectBase + sec[j].reserved1;
                        for (uint32_t k = 0; k < count; k++) {
                            uint32_t symIdx = indirectIndices[k];
                            if (symIdx == INDIRECT_SYMBOL_ABS || symIdx == INDIRECT_SYMBOL_LOCAL) continue;
                            uint32_t strOffset = symBase[symIdx].n_un.n_strx;
                            const char* name = strBase + strOffset;
                            if (name[0] == '_' && strcmp(name + 1, symbolName) == 0) {
                                size_t pageSize = (size_t)sysconf(_SC_PAGESIZE);
                                uintptr_t page = (uintptr_t)&ptrs[k] & ~(pageSize - 1);
                                if (mprotect((void*)page, pageSize, PROT_READ | PROT_WRITE) == 0) {
                                    ptrs[k] = replacement;
                                }
                            }
                        }
                    }
                }
            }
        }
        cmd = (struct load_command*)((uintptr_t)cmd + cmd->cmdsize);
    }
}

__attribute__((constructor))
static void InitSSAOHooks() {
    // 1. Swizzle EAGLContext
    Class eaglCls = objc_getClass("EAGLContext");
    if (eaglCls) {
        Method m1 = class_getInstanceMethod(eaglCls, @selector(presentRenderbuffer:));
        Method m2 = class_getInstanceMethod(eaglCls, @selector(ssao_presentRenderbuffer:));
        if (m1 && m2) method_exchangeImplementations(m1, m2);
    }

    // 2. Deteksi pasif CAMetalLayer (untuk cek apakah game memakai Metal)
    Class metalCls = objc_getClass("CAMetalLayer");
    if (metalCls) {
        SEL sel = @selector(nextDrawable);
        Method origM = class_getInstanceMethod(metalCls, sel);
        if (origM) {
            IMP origIMP = method_getImplementation(origM);
            IMP newIMP = imp_implementationWithBlock(^id(id self) {
                g_metalFrames++;
                return ((id (*)(id, SEL))origIMP)(self, sel);
            });
            method_setImplementation(origM, newIMP);
        }
    }

    // 3. Hook eglSwapBuffers (jika game berjalan lewat ANGLE / libEGL)
    void* sym = dlsym(RTLD_DEFAULT, "eglSwapBuffers");
    if (sym) {
        orig_eglSwapBuffers = (eglSwapBuffers_t)sym;
        uint32_t imgCount = _dyld_image_count();
        for (uint32_t i = 0; i < imgCount; i++) {
            const char* imgName = _dyld_get_image_name(i);
            if (imgName && strstr(imgName, "SSAO_Mod") != NULL) continue;
            RebindSymbolInImage(_dyld_get_image_header(i), _dyld_get_image_vmaddr_slide(i),
                                "eglSwapBuffers", (void*)hooked_eglSwapBuffers);
        }
    }
}
