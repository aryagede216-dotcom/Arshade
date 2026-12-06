#import <Foundation/Foundation.h>
#import <OpenGLES/EAGL.h>
#import <OpenGLES/ES3/gl.h>
#import <OpenGLES/ES3/glext.h>
#import <mach-o/dyld.h>
#import <mach-o/loader.h>
#import <mach-o/nlist.h>
#import <dlfcn.h>
#import <string.h>
#import <stdlib.h>
#import <stdio.h>

// ============================================================================
// 1. Minimal Mach-O Arm64 Symbol Rebinder (Fishhook) untuk iOS Non-Jailbreak
// ============================================================================
struct rebinding {
    const char *name;
    void *replacement;
    void **replaced;
};

struct rebindings_entry {
    struct rebinding *rebindings;
    size_t rebindings_nel;
    struct rebindings_entry *next;
};

static struct rebindings_entry *_rebindings_head = NULL;

static int prepend_rebindings(struct rebindings_entry **rebindings_head,
                              struct rebinding rebindings[],
                              size_t nel) {
    struct rebindings_entry *new_entry = (struct rebindings_entry *)malloc(sizeof(struct rebindings_entry));
    if (!new_entry) return -1;
    new_entry->rebindings = (struct rebinding *)malloc(sizeof(struct rebinding) * nel);
    if (!new_entry->rebindings) {
        free(new_entry);
        return -1;
    }
    memcpy(new_entry->rebindings, rebindings, sizeof(struct rebinding) * nel);
    new_entry->rebindings_nel = nel;
    new_entry->next = *rebindings_head;
    *rebindings_head = new_entry;
    return 0;
}

static void perform_rebinding_with_section(struct rebindings_entry *rebindings,
                                           struct section_64 *section,
                                           intptr_t slide,
                                           struct nlist_64 *symtab,
                                           char *strtab,
                                           uint32_t *indirect_symtab) {
    uint32_t *indirect_symbol_indices = indirect_symtab + section->reserved1;
    void **indirect_symbol_bindings = (void **)((uintptr_t)slide + section->addr);

    for (uint i = 0; i < section->size / sizeof(void *); i++) {
        uint32_t symtab_index = indirect_symbol_indices[i];
        if (symtab_index == INDIRECT_SYMBOL_ABS || symtab_index == INDIRECT_SYMBOL_LOCAL ||
            symtab_index == (INDIRECT_SYMBOL_LOCAL | INDIRECT_SYMBOL_ABS)) {
            continue;
        }
        uint32_t strtab_offset = symtab[symtab_index].n_un.n_strx;
        char *symbol_name = strtab + strtab_offset;
        if (strnlen(symbol_name, 2) < 2) continue;

        struct rebindings_entry *cur = rebindings;
        while (cur) {
            for (size_t j = 0; j < cur->rebindings_nel; j++) {
                if (strcmp(&symbol_name[1], cur->rebindings[j].name) == 0) {
                    if (cur->rebindings[j].replaced != NULL &&
                        indirect_symbol_bindings[i] != cur->rebindings[j].replacement) {
                        *(cur->rebindings[j].replaced) = indirect_symbol_bindings[i];
                    }
                    indirect_symbol_bindings[i] = cur->rebindings[j].replacement;
                    goto symbol_loop;
                }
            }
            cur = cur->next;
        }
    symbol_loop:;
    }
}

static void rebind_symbols_for_image(struct rebindings_entry *rebindings,
                                     const struct mach_header *header,
                                     intptr_t slide) {
    Dl_info info;
    if (dladdr(header, &info) == 0) return;

    struct segment_command_64 *cur_seg_cmd;
    struct segment_command_64 *linkedit_segment = NULL;
    struct symtab_command *symtab_cmd = NULL;
    struct dysymtab_command *dysymtab_cmd = NULL;

    uintptr_t cur = (uintptr_t)header + sizeof(struct mach_header_64);
    for (uint i = 0; i < header->ncmds; i++, cur += cur_seg_cmd->cmdsize) {
        cur_seg_cmd = (struct segment_command_64 *)cur;
        if (cur_seg_cmd->cmd == LC_SEGMENT_64) {
            if (strcmp(cur_seg_cmd->segname, SEG_LINKEDIT) == 0) {
                linkedit_segment = cur_seg_cmd;
            }
        } else if (cur_seg_cmd->cmd == LC_SYMTAB) {
            symtab_cmd = (struct symtab_command *)cur_seg_cmd;
        } else if (cur_seg_cmd->cmd == LC_DYSYMTAB) {
            dysymtab_cmd = (struct dysymtab_command *)cur_seg_cmd;
        }
    }

    if (!symtab_cmd || !dysymtab_cmd || !linkedit_segment || !dysymtab_cmd->nindirectsyms) return;

    uintptr_t linkedit_base = (uintptr_t)slide + linkedit_segment->vmaddr - linkedit_segment->fileoff;
    struct nlist_64 *symtab = (struct nlist_64 *)(linkedit_base + symtab_cmd->symoff);
    char *strtab = (char *)(linkedit_base + symtab_cmd->stroff);
    uint32_t *indirect_symtab = (uint32_t *)(linkedit_base + dysymtab_cmd->indirectsymoff);

    cur = (uintptr_t)header + sizeof(struct mach_header_64);
    for (uint i = 0; i < header->ncmds; i++, cur += cur_seg_cmd->cmdsize) {
        cur_seg_cmd = (struct segment_command_64 *)cur;
        if (cur_seg_cmd->cmd == LC_SEGMENT_64) {
            if (strcmp(cur_seg_cmd->segname, SEG_DATA) != 0 &&
                strcmp(cur_seg_cmd->segname, "__DATA_CONST") != 0) {
                continue;
            }
            for (uint j = 0; j < cur_seg_cmd->nsects; j++) {
                struct section_64 *sect = (struct section_64 *)(cur + sizeof(struct segment_command_64)) + j;
                if ((sect->flags & SECTION_TYPE) == S_LAZY_SYMBOL_POINTERS ||
                    (sect->flags & SECTION_TYPE) == S_NON_LAZY_SYMBOL_POINTERS) {
                    perform_rebinding_with_section(rebindings, sect, slide, symtab, strtab, indirect_symtab);
                }
            }
        }
    }
}

static void _rebind_symbols_for_image(const struct mach_header *header, intptr_t slide) {
    rebind_symbols_for_image(_rebindings_head, header, slide);
}

static int rebind_symbols(struct rebinding rebindings[], size_t rebindings_nel) {
    int retval = prepend_rebindings(&_rebindings_head, rebindings, rebindings_nel);
    if (retval < 0) return retval;
    if (!_rebindings_head->next) {
        _dyld_register_func_for_add_image(_rebind_symbols_for_image);
    } else {
        uint32_t c = _dyld_image_count();
        for (uint32_t i = 0; i < c; i++) {
            _rebind_symbols_for_image(_dyld_get_image_header(i), _dyld_get_image_vmaddr_slide(i));
        }
    }
    return 0;
}

// ============================================================================
// 2. OpenGL ES AML Post-Processing Pipeline
// ============================================================================
static GLuint gProgram = 0;
static GLuint gScreenTex = 0;
static GLuint gCopyFBO = 0;
static GLuint gPresentFBO = 0;
static GLuint gVBO = 0;
static GLint gTexWidth = 0;
static GLint gTexHeight = 0;

static uint64_t gFrameCount = 0;
static GLint    gLastWidth = 0;
static GLint    gLastHeight = 0;
static GLenum   gLastGLError = GL_NO_ERROR;
static bool     gDidDrawThisFrame = false;
static char     gDebugBuffer[128] = "Menunggu frame render...";

// Variabel kontrol dari Lua FFI
static bool  gAMLEnabled  = false;
static float gAMLVibrance = 0.65f;
static float gAMLBloom    = 0.45f;
static float gAMLContrast = 1.16f;
static float gAMLSharpen  = 0.35f;
static float gAMLWarmth   = 0.40f;

static bool  gOverlayActive = false;
static float gOverlayX = 0.0f, gOverlayY = 0.0f, gOverlayW = 0.0f, gOverlayH = 0.0f;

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
    __attribute__((visibility("default"))) const char* GetAMLDebugInfo(void) {
        snprintf(gDebugBuffer, sizeof(gDebugBuffer), "Hook: %s | Frame: %llu | Res: %dx%d | GL: 0x%X",
                 (gFrameCount > 0) ? "AKTIF" : "MENUNGGU",
                 (unsigned long long)gFrameCount,
                 gLastWidth, gLastHeight, gLastGLError);
        return gDebugBuffer;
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
        float weight = smoothstep(0.48, 0.90, luma);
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

    // Area jendela menu ImGui tetap jernih tanpa perubahan warna
    if (uOverlayActive > 0.5) {
        if (vUV.x >= uOverlayRect.x && vUV.x <= (uOverlayRect.x + uOverlayRect.z) &&
            vUV.y >= uOverlayRect.y && vUV.y <= (uOverlayRect.y + uOverlayRect.w)) {
            gl_FragColor = vec4(baseColor, 1.0);
            return;
        }
    }

    // 1. Sharpening detail jalan & kendaraan
    vec3 color = applySharpen(baseColor, vUV, uTexelSize, uSharpen);

    // 2. Radiosity / Sky Bloom ala AML
    color += sampleBloom(vUV, uTexelSize, uBloom);

    // 3. Vibrance ala Colorcycle
    color = applyVibrance(color, uVibrance);

    // 4. Filmic Contrast
    color = (color - 0.5) * uContrast + 0.5;

    // 5. SkyGfx Sun Warmth & Sky Tint
    color.r *= (1.0 + uWarmth * 0.16);
    color.g *= (1.0 + uWarmth * 0.05);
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

    if (gPresentFBO == 0) {
        glGenFramebuffers(1, &gPresentFBO);
    }

    if (gScreenTex == 0 || gCopyFBO == 0 || gTexWidth != width || gTexHeight != height) {
        if (gScreenTex != 0) glDeleteTextures(1, &gScreenTex);
        if (gCopyFBO != 0) glDeleteFramebuffers(1, &gCopyFBO);

        glGenTextures(1, &gScreenTex);
        glBindTexture(GL_TEXTURE_2D, gScreenTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

        glGenFramebuffers(1, &gCopyFBO);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, gCopyFBO);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, gScreenTex, 0);

        gTexWidth = width;
        gTexHeight = height;
    }
}

// ============================================================================
// 3. Hook Fungsi C OpenGL ES (glDrawElements, glDrawArrays, glBindRenderbuffer)
// ============================================================================
static void (*orig_glDrawElements)(GLenum mode, GLsizei count, GLenum type, const void *indices) = NULL;
static void (*orig_glDrawArrays)(GLenum mode, GLint first, GLsizei count) = NULL;
static void (*orig_glBindRenderbuffer)(GLenum target, GLuint renderbuffer) = NULL;

static void hook_glDrawElements(GLenum mode, GLsizei count, GLenum type, const void *indices) {
    gDidDrawThisFrame = true;
    if (orig_glDrawElements) {
        orig_glDrawElements(mode, count, type, indices);
    } else {
        glDrawElements(mode, count, type, indices);
    }
}

static void hook_glDrawArrays(GLenum mode, GLint first, GLsizei count) {
    gDidDrawThisFrame = true;
    if (orig_glDrawArrays) {
        orig_glDrawArrays(mode, first, count);
    } else {
        glDrawArrays(mode, first, count);
    }
}

static void applyAMLShaderToRenderbuffer(GLuint presentRB, GLint width, GLint height) {
    while (glGetError() != GL_NO_ERROR) {}

    GLint prevDrawFBO = 0, prevReadFBO = 0;
    GLint prevProgram = 0, prevTex = 0, prevActiveTex = 0, prevVBO = 0, prevVAO = 0;
    GLint prevViewport[4] = {0};

    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDrawFBO);
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prevReadFBO);
    glGetIntegerv(GL_CURRENT_PROGRAM, &prevProgram);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevVBO);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVAO);
    glGetIntegerv(GL_VIEWPORT, prevViewport);

    GLboolean wasDepthTest = glIsEnabled(GL_DEPTH_TEST);
    GLboolean wasBlend     = glIsEnabled(GL_BLEND);
    GLboolean wasCullFace  = glIsEnabled(GL_CULL_FACE);
    GLboolean wasScissor   = glIsEnabled(GL_SCISSOR_TEST);

    initPipelineIfNeeded(width, height);

    if (gProgram != 0 && gScreenTex != 0 && gCopyFBO != 0 && gPresentFBO != 0 && gVBO != 0) {
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glDisable(GL_CULL_FACE);
        glDisable(GL_SCISSOR_TEST);

        glBindFramebuffer(GL_FRAMEBUFFER, gPresentFBO);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, presentRB);

        // Salin layar saat ini (termasuk efek SSAO) ke gScreenTex
        glBindFramebuffer(GL_READ_FRAMEBUFFER, gPresentFBO);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, gCopyFBO);
        glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);

        GLenum err = glGetError();
        if (err != GL_NO_ERROR) {
            glBindFramebuffer(GL_FRAMEBUFFER, gPresentFBO);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, gScreenTex);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, width, height);
            err = glGetError();
        }
        gLastGLError = err;

        // Render kembali efek shader AML langsung ke presentRB
        glBindFramebuffer(GL_FRAMEBUFFER, gPresentFBO);
        glBindVertexArray(0);
        glViewport(0, 0, width, height);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, gScreenTex);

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

        if (orig_glDrawArrays) {
            orig_glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        } else {
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        }

        glDisableVertexAttribArray(1);
    }

    glBindVertexArray((GLuint)prevVAO);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)prevDrawFBO);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)prevReadFBO);
    if (orig_glBindRenderbuffer) {
        orig_glBindRenderbuffer(GL_RENDERBUFFER, presentRB);
    }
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

static void hook_glBindRenderbuffer(GLenum target, GLuint renderbuffer) {
    if (orig_glBindRenderbuffer) {
        orig_glBindRenderbuffer(target, renderbuffer);
    } else {
        glBindRenderbuffer(target, renderbuffer);
    }

    if (target == GL_RENDERBUFFER && renderbuffer != 0 && gDidDrawThisFrame) {
        GLint fmt = 0, w = 0, h = 0;
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_INTERNAL_FORMAT, &fmt);
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_WIDTH, &w);
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_HEIGHT, &h);

        // Pastikan renderbuffer ini adalah layar utama (bukan depth/stencil buffer)
        bool isDepthOrStencil = (fmt == 0x81A5 || fmt == 0x81A6 || fmt == 0x81A7 || fmt == 0x88F0 || fmt == 0x8D48);
        if (!isDepthOrStencil && w >= 640 && h >= 320) {
            gDidDrawThisFrame = false;
            gFrameCount++;
            gLastWidth = w;
            gLastHeight = h;

            if (gAMLEnabled) {
                applyAMLShaderToRenderbuffer(renderbuffer, w, h);
            }
        }
    }
}

__attribute__((constructor))
static void initializeAMLGraphics() {
    struct rebinding rebindings[] = {
        { "glDrawElements", (void *)hook_glDrawElements, (void **)&orig_glDrawElements },
        { "glDrawArrays", (void *)hook_glDrawArrays, (void **)&orig_glDrawArrays },
        { "glBindRenderbuffer", (void *)hook_glBindRenderbuffer, (void **)&orig_glBindRenderbuffer }
    };
    rebind_symbols(rebindings, 3);
}
