#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// Kontrol SSAO_Mod
static bool  g_shaderEnabled    = false;
static float g_mxaoIntensity    = 1.40f;
static float g_mxaoRadius       = 1.10f;
static float g_bloomIntensity   = 0.75f;
static float g_sharpen          = 0.25f;
static float g_contrast         = 1.10f;
static float g_saturation       = 1.05f;
static float g_technicolor      = 0.80f;

// Kontrol AML Graphics
static bool  g_amlEnabled       = false;
static float g_amlVibrance      = 0.65f;
static float g_amlBloom         = 0.45f;
static float g_amlContrast      = 1.16f;
static float g_amlSharpen       = 0.35f;
static float g_amlWarmth        = 0.40f;

// Area pengecualian jendela menu ImGui
static bool  g_ovActive         = false;
static float g_ovX              = 0.0f;
static float g_ovY              = 0.0f;
static float g_ovW              = 0.0f;
static float g_ovH              = 0.0f;

static char  g_amlDebugBuf[128] = "Metal Hook: SIAP";

struct ShaderUniforms {
    float ssaoEnabled;
    float mxaoIntensity;
    float mxaoRadius;
    float bloomIntensity;

    float sharpen;
    float contrast;
    float saturation;
    float technicolor;

    float amlEnabled;
    float amlVibrance;
    float amlBloom;
    float amlContrast;

    float amlSharpen;
    float amlWarmth;
    float resX;
    float resY;

    float ovActive;
    float ovX;
    float ovY;
    float ovW;

    float ovH;
    float _pad0;
    float _pad1;
    float _pad2;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;
static Class                      g_rpdCls       = Nil;

static const char kMetalShaderCStr[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float ssaoEnabled;
    float mxaoIntensity;
    float mxaoRadius;
    float bloomIntensity;

    float sharpen;
    float contrast;
    float saturation;
    float technicolor;

    float amlEnabled;
    float amlVibrance;
    float amlBloom;
    float amlContrast;

    float amlSharpen;
    float amlWarmth;
    float resX;
    float resY;

    float ovActive;
    float ovX;
    float ovY;
    float ovW;

    float ovH;
    float _pad0;
    float _pad1;
    float _pad2;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut vs_main(uint vid [[vertex_id]]) {
    constexpr float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    constexpr float2 uv[3]  = { float2(0.0, 1.0),  float2(2.0, 1.0),  float2(0.0, -1.0) };
    VertexOut out;
    out.position = float4(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

inline half getLuma(half3 c) {
    return dot(c, half3(0.2126h, 0.7152h, 0.0722h));
}

inline bool isInImGuiRect(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5f || u.ovW <= 0.005f || u.ovH <= 0.005f) return false;
    return (uv.x >= u.ovX && uv.x <= (u.ovX + u.ovW) &&
            uv.y >= u.ovY && uv.y <= (u.ovY + u.ovH));
}

constant float2 kSpiral[8] = {
    float2( 0.45,  0.00), float2(-0.45,  0.00),
    float2( 0.00,  0.45), float2( 0.00, -0.45),
    float2( 0.75,  0.75), float2(-0.75,  0.75),
    float2( 0.75, -0.75), float2(-0.75, -0.75)
};

// Half-Resolution Pass: Smooth MXAO (R) + HDR / AML Radiosity Bloom (GBA)
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;

    if (isInImGuiRect(uv, u)) {
        return half4(1.0h, 0.0h, 0.0h, 0.0h);
    }

    half3 centerCol = colorTex.sample(s, uv).rgb;
    half centerLuma = getLuma(centerCol);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    // --- 1. MXAO (Aktif jika SSAO ON) ---
    half ao = 1.0h;
    if (u.ssaoEnabled > 0.5f && u.mxaoIntensity > 0.01f && uv.y > 0.02) {
        float rad = max(1.5, u.mxaoRadius * 13.0 * (u.resY / 1080.0));
        half occ = 0.0h;
        for (int i = 0; i < 8; i++) {
            float2 sUV = clamp(uv + kSpiral[i] * texel * rad, float2(0.002), float2(0.998));
            half sLuma = getLuma(colorTex.sample(s, sUV).rgb);
            half diff = sLuma - centerLuma;
            if (diff > 0.008h && diff < 0.45h) {
                half weight = (i < 4) ? 1.15h : 0.85h;
                occ += smoothstep(0.008h, 0.22h, diff) * weight;
            }
        }
        ao = 1.0h - saturate((occ / 8.0h) * half(u.mxaoIntensity * 1.15f));
    }

    // --- 2. HDR Soft-Knee Bloom & AML Sky Radiosity Bloom ---
    half3 bloomSum = half3(0.0h);
    bool doSSAO = (u.ssaoEnabled > 0.5f && u.bloomIntensity > 0.01f);
    bool doAML  = (u.amlEnabled > 0.5f && u.amlBloom > 0.01f);

    if (doSSAO || doAML) {
        float radiusMult = doAML ? 7.8 : 6.5;
        float bloomRad = radiusMult * (u.resY / 1080.0);
        half kneeStart = doAML ? 0.45h : 0.52h;

        for (int i = 0; i < 8; i++) {
            float2 bUV = clamp(uv + kSpiral[i] * texel * bloomRad, float2(0.002), float2(0.998));
            half3 bCol = colorTex.sample(s, bUV).rgb;
            half bLum = getLuma(bCol);
            half knee = smoothstep(kneeStart, 0.92h, bLum);
            bloomSum += bCol * knee;
        }
        bloomSum *= 0.125h;
    }

    return half4(ao, bloomSum.r, bloomSum.g, bloomSum.b);
}

// Full-Resolution Composite Pass: SSAO + AML Shaders
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    half4 base = colorTex.sample(s, uv);
    if (isInImGuiRect(uv, u)) return base;

    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    half3 col = base.rgb;

    half3 nL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
    half3 nR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
    half3 nD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
    half3 nU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;

    half lC = getLuma(col);
    half lL = getLuma(nL);
    half lR = getLuma(nR);
    half lD = getLuma(nD);
    half lU = getLuma(nU);

    half lMin = min(lC, min(min(lL, lR), min(lD, lU)));
    half lMax = max(lC, max(max(lL, lR), max(lD, lU)));
    half edgeContrast = lMax - lMin;

    // 1. Subpixel Edge Anti-Aliasing (SSAO Mode)
    if (u.ssaoEnabled > 0.5f && edgeContrast > 0.18h) {
        half3 avgNeighbors = 0.25h * (nL + nR + nD + nU);
        half aaBlend = smoothstep(0.18h, 0.55h, edgeContrast) * 0.28h;
        col = mix(col, avgNeighbors, aaBlend);
    }

    // 2. Adaptive Sharpening (SSAO CAS + AML Texture Sharpen)
    float totalSharpen = 0.0f;
    if (u.ssaoEnabled > 0.5f) totalSharpen += u.sharpen * 1.45f;
    if (u.amlEnabled > 0.5f)  totalSharpen += u.amlSharpen * 1.25f;
    totalSharpen = min(totalSharpen, 2.2f);

    if (totalSharpen > 0.01f) {
        half3 blur = 0.25h * (nL + nR + nD + nU);
        half3 detail = col - blur;
        half edgeDamp = 1.0h - smoothstep(0.20h, 0.60h, edgeContrast);
        col += detail * half(totalSharpen) * edgeDamp;
    }

    // 3. Denoised MXAO & Wide Bloom (SSAO + AML Radiosity)
    bool hasAO = (u.ssaoEnabled > 0.5f && u.mxaoIntensity > 0.01f);
    float totalBloom = 0.0f;
    if (u.ssaoEnabled > 0.5f) totalBloom += u.bloomIntensity * 0.65f;
    if (u.amlEnabled > 0.5f)  totalBloom += u.amlBloom * 0.72f;

    if (hasAO || totalBloom > 0.01f) {
        float2 halfTexel = texel * 1.5;
        half4 aux0 = aoTex.sample(s, uv + float2(-halfTexel.x, -halfTexel.y));
        half4 aux1 = aoTex.sample(s, uv + float2( halfTexel.x, -halfTexel.y));
        half4 aux2 = aoTex.sample(s, uv + float2(-halfTexel.x,  halfTexel.y));
        half4 aux3 = aoTex.sample(s, uv + float2( halfTexel.x,  halfTexel.y));
        half4 auxSmooth = 0.25h * (aux0 + aux1 + aux2 + aux3);

        if (hasAO) {
            half skyProtect = 1.0h - smoothstep(0.75h, 0.95h, lC);
            half finalAO = mix(1.0h, auxSmooth.r, 0.85h * skyProtect);
            col *= finalAO;
        }

        if (totalBloom > 0.01f) {
            half3 glow = auxSmooth.gba;
            col += glow * half(totalBloom) * (1.0h - col * 0.32h);
        }
    }

    // 4. SSAO Mode: Technicolor 2 & ENB Color Grading
    if (u.ssaoEnabled > 0.5f) {
        if (u.technicolor > 0.01f) {
            half3 rMat = half3(1.05h, -0.04h, -0.02h);
            half3 gMat = half3(-0.03h, 1.06h, -0.03h);
            half3 bMat = half3(-0.02h, -0.04h, 1.08h);
            half3 techCol = half3(dot(col, rMat), dot(col, gMat), dot(col, bMat));
            techCol = techCol - (half3(1.0h) - techCol) * techCol * 0.14h;
            col = mix(col, saturate(techCol), half(u.technicolor * 0.55f));
        }

        half lum = getLuma(col);
        half maxC = max(col.r, max(col.g, col.b));
        half minC = min(col.r, min(col.g, col.b));
        half curSat = maxC - minC;
        half dynSat = half(u.saturation) + (1.0h - curSat) * (half(u.saturation) - 1.0h) * 0.35h;
        col = mix(half3(lum), col, max(0.0h, dynSat));

        col = (col - 0.5h) * half(u.contrast) + 0.5h;
        col = saturate(col);
        col = mix(col, col * col * (3.0h - 2.0h * col), 0.18h);
    }

    // 5. AML Mode: Colorcycle Vibrance + SkyGfx Sun Warmth + Filmic Contrast
    if (u.amlEnabled > 0.5f) {
        // Colorcycle Smart Vibrance (meningkatkan warna langit, rumput, & mobil)
        half lumAml = getLuma(col);
        half maxAml = max(col.r, max(col.g, col.b));
        half minAml = min(col.r, min(col.g, col.b));
        half satAml = maxAml - minAml;
        half vibBoost = 1.0h + half(u.amlVibrance) * (1.0h - satAml);
        col = mix(half3(lumAml), col, max(0.0h, vibBoost));

        // SkyGfx Sun Warmth (cahaya matahari hangat + bayangan sejuk alami)
        half warm = half(u.amlWarmth);
        half sunMask = smoothstep(0.18h, 0.85h, lumAml);
        col.r *= (1.0h + warm * 0.16h * sunMask);
        col.g *= (1.0h + warm * 0.05h * sunMask);
        col.b *= (1.0h - warm * 0.05h * sunMask + warm * 0.04h * (1.0h - sunMask));

        // AML Deep Contrast & ACES Highlight Roll-off
        col = (col - 0.5h) * half(u.amlContrast) + 0.5h;
        col = saturate(col);
        half3 aces = (col * (2.51h * col + 0.03h)) / (col * (2.43h * col + 0.59h) + 0.14h);
        col = mix(col, aces, 0.22h);
    }

    return half4(saturate(col), base.a);
}
)METAL";

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) return false;

        id<MTLFunction> vs     = [lib newFunctionWithName:@"vs_main"];
        id<MTLFunction> fsAO   = [lib newFunctionWithName:@"fs_ao_pass"];
        id<MTLFunction> fsComp = [lib newFunctionWithName:@"fs_composite_pass"];
        if (!vs || !fsAO || !fsComp) return false;

        Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
        if (!descCls) return false;

        MTLRenderPipelineDescriptor *aoDesc = [[descCls alloc] init];
        aoDesc.vertexFunction = vs;
        aoDesc.fragmentFunction = fsAO;
        aoDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        g_aoPipeline = [device newRenderPipelineStateWithDescriptor:aoDesc error:&err];

        MTLRenderPipelineDescriptor *compDesc = [[descCls alloc] init];
        compDesc.vertexFunction = vs;
        compDesc.fragmentFunction = fsComp;
        compDesc.colorAttachments[0].pixelFormat = format;
        g_compPipeline = [device newRenderPipelineStateWithDescriptor:compDesc error:&err];

        if (!g_aoPipeline || !g_compPipeline) return false;
        g_mtlFormat = format;
        g_rpdCls = objc_getClass("MTLRenderPassDescriptor");
    }

    if (!g_mtlCopyTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        if (!tdCls) return false;

        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];

        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w/2 height:h/2 mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }
    return true;
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    if ((!g_shaderEnabled && !g_amlEnabled) || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    @autoreleasepool {
        id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
        if (!targetTex) return;
        NSUInteger w = targetTex.width;
        NSUInteger h = targetTex.height;

        if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h) || !g_rpdCls) return;

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(w,h,1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        [blit endEncoding];

        ShaderUniforms u = {
            g_shaderEnabled ? 1.0f : 0.0f, g_mxaoIntensity, g_mxaoRadius, g_bloomIntensity,
            g_sharpen, g_contrast, g_saturation, g_technicolor,
            g_amlEnabled ? 1.0f : 0.0f, g_amlVibrance, g_amlBloom, g_amlContrast,
            g_amlSharpen, g_amlWarmth, (float)w, (float)h,
            g_ovActive ? 1.0f : 0.0f, g_ovX, g_ovY, g_ovW,
            g_ovH, 0.0f, 0.0f, 0.0f
        };

        bool needHalfRes = (g_shaderEnabled && (g_mxaoIntensity > 0.01f || g_bloomIntensity > 0.01f)) ||
                           (g_amlEnabled && g_amlBloom > 0.01f);

        if (needHalfRes) {
            MTLRenderPassDescriptor *aoRPD = [g_rpdCls renderPassDescriptor];
            aoRPD.colorAttachments[0].texture = g_mtlAOTex;
            aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
            [aoEnc setRenderPipelineState:g_aoPipeline];
            [aoEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
            [aoEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [aoEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [aoEnc endEncoding];
        }

        MTLRenderPassDescriptor *compRPD = [g_rpdCls renderPassDescriptor];
        compRPD.colorAttachments[0].texture = targetTex;
        compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
        [compEnc setRenderPipelineState:g_compPipeline];
        [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [compEnc setFragmentTexture:g_mtlAOTex atIndex:1];
        [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [compEnc endEncoding];
    }
}

extern "C" {
    // Ekspor fungsi SSAO
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)   { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetMXAOIntensity(float v)    { g_mxaoIntensity = v; }
    __attribute__((visibility("default"))) void SetMXAORadius(float v)       { g_mxaoRadius = v; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float v)   { g_bloomIntensity = v; }
    __attribute__((visibility("default"))) void SetSharpen(float v)          { g_sharpen = v; }
    __attribute__((visibility("default"))) void SetContrast(float v)         { g_contrast = v; }
    __attribute__((visibility("default"))) void SetSaturation(float v)       { g_saturation = v; }
    __attribute__((visibility("default"))) void SetTechnicolor(float v)      { g_technicolor = v; }
    __attribute__((visibility("default"))) void SetOverlayRect(bool a, float x, float y, float w, float h) {
        g_ovActive = a; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }

    // Ekspor fungsi AML Graphics
    __attribute__((visibility("default"))) void SetAMLEnabled(bool enabled)    { g_amlEnabled = enabled; }
    __attribute__((visibility("default"))) void SetAMLVibrance(float v)      { g_amlVibrance = v; }
    __attribute__((visibility("default"))) void SetAMLBloom(float v)         { g_amlBloom = v; }
    __attribute__((visibility("default"))) void SetAMLContrast(float v)      { g_amlContrast = v; }
    __attribute__((visibility("default"))) void SetAMLSharpen(float v)       { g_amlSharpen = v; }
    __attribute__((visibility("default"))) void SetAMLWarmth(float v)        { g_amlWarmth = v; }
    __attribute__((visibility("default"))) void SetAMLOverlayRect(bool a, float x, float y, float w, float h) {
        g_ovActive = a; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }
    __attribute__((visibility("default"))) const char* GetAMLDebugInfo(void) {
        snprintf(g_amlDebugBuf, sizeof(g_amlDebugBuf), "Metal: %s | Res: %lux%lu | SSAO:%s AML:%s",
                 g_mtlDevice ? "AKTIF" : "INIT",
                 (unsigned long)g_mtlW, (unsigned long)g_mtlH,
                 g_shaderEnabled ? "ON" : "OFF",
                 g_amlEnabled ? "ON" : "OFF");
        return g_amlDebugBuf;
    }
}

static IMP orig_presentDrawable = NULL;
static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
}

__attribute__((constructor))
static void InitGraphicsHooks() {
    @autoreleasepool {
        dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_NOW);
        dlopen("/System/Library/Frameworks/QuartzCore.framework/QuartzCore", RTLD_NOW);
        typedef id<MTLDevice> (*PFN_MTLCreateSystemDefaultDevice)(void);
        PFN_MTLCreateSystemDefaultDevice fnDev = (PFN_MTLCreateSystemDefaultDevice)dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
        if (fnDev) {
            g_mtlDevice = fnDev();
            if (g_mtlDevice) {
                id<MTLCommandQueue> q = [g_mtlDevice newCommandQueue];
                id<MTLCommandBuffer> cb = [q commandBuffer];
                Class cbCls = [cb class];
                if (cbCls) {
                    Method m = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                    if (m) { orig_presentDrawable = method_getImplementation(m); method_setImplementation(m, (IMP)hooked_presentDrawable); }
                }
            }
        }
    }
}
