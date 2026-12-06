#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

static bool  g_shaderEnabled    = false;
static float g_mxaoIntensity    = 1.40f;
static float g_mxaoRadius       = 1.10f;
static float g_bloomIntensity   = 0.75f;
static float g_sharpen          = 0.25f;
static float g_contrast         = 1.10f;
static float g_saturation       = 1.05f;
static float g_technicolor      = 0.80f;

static bool  g_ovActive         = false;
static float g_ovX              = 0.0f;
static float g_ovY              = 0.0f;
static float g_ovW              = 0.0f;
static float g_ovH              = 0.0f;

struct ShaderUniforms {
    float mxaoIntensity;
    float mxaoRadius;
    float bloomIntensity;
    float sharpen;
    float contrast;
    float saturation;
    float technicolor;
    float resX;
    float resY;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
    float _pad0;
    float _pad1;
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
    float mxaoIntensity;
    float mxaoRadius;
    float bloomIntensity;
    float sharpen;
    float contrast;
    float saturation;
    float technicolor;
    float resX;
    float resY;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
    float _pad0;
    float _pad1;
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

// Pola spiral 8-titik dengan variasi jarak agar MXAO & Bloom halus tanpa garis patah
constant float2 kSpiral[8] = {
    float2( 0.45,  0.00), float2(-0.45,  0.00),
    float2( 0.00,  0.45), float2( 0.00, -0.45),
    float2( 0.75,  0.75), float2(-0.75,  0.75),
    float2( 0.75, -0.75), float2(-0.75, -0.75)
};

// Half-Resolution Pass: Menghitung Smooth MXAO (R) + HDR Soft-Knee Bloom (GBA) sekaligus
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

    // --- 1. MXAO (Ambient Occlusion Halus) ---
    half ao = 1.0h;
    if (u.mxaoIntensity > 0.01f && uv.y > 0.02) {
        float rad = max(1.5, u.mxaoRadius * 13.0 * (u.resY / 1080.0));
        half occ = 0.0h;
        for (int i = 0; i < 8; i++) {
            float2 sUV = clamp(uv + kSpiral[i] * texel * rad, float2(0.002), float2(0.998));
            half sLuma = getLuma(colorTex.sample(s, sUV).rgb);
            half diff = sLuma - centerLuma;
            // Hindari halo pada langit terang, fokus pada celah objek & tanah
            if (diff > 0.008h && diff < 0.45h) {
                half weight = (i < 4) ? 1.15h : 0.85h;
                occ += smoothstep(0.008h, 0.22h, diff) * weight;
            }
        }
        ao = 1.0h - saturate((occ / 8.0h) * half(u.mxaoIntensity * 1.15));
    }

    // --- 2. HDR Soft-Knee Bloom (Hanya cahaya terang yang berpendar seperti ENB PC) ---
    half3 bloomSum = half3(0.0h);
    if (u.bloomIntensity > 0.01f) {
        float bloomRad = 6.5 * (u.resY / 1080.0);
        for (int i = 0; i < 8; i++) {
            float2 bUV = clamp(uv + kSpiral[i] * texel * bloomRad, float2(0.002), float2(0.998));
            half3 bCol = colorTex.sample(s, bUV).rgb;
            half bLum = getLuma(bCol);
            // Soft-knee threshold di sekitar luma 0.58 agar bayangan gelap tidak ikut berkabut
            half knee = smoothstep(0.52h, 0.92h, bLum);
            bloomSum += bCol * knee;
        }
        bloomSum *= 0.125h; // Bagi 8
    }

    return half4(ao, bloomSum.r, bloomSum.g, bloomSum.b);
}

// Full-Resolution Composite Pass: Denoise AO + Edge AA + CAS Sharpen + ENB Bloom + Technicolor 2 + Filmic Grade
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

    // Sample 4 tetangga utama (dipakai bersama untuk Edge Smoothing & CAS Sharpening)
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

    // 1. Subpixel Edge Anti-Aliasing (Menghaluskan garis bergerigi poligon mobile)
    if (edgeContrast > 0.18h) {
        half3 avgNeighbors = 0.25h * (nL + nR + nD + nU);
        half aaBlend = smoothstep(0.18h, 0.55h, edgeContrast) * 0.28h;
        col = mix(col, avgNeighbors, aaBlend);
    }

    // 2. FidelityFX CAS-Style Adaptive Sharpening (Tajam HD tanpa white halo)
    if (u.sharpen > 0.01f) {
        half3 blur = 0.25h * (nL + nR + nD + nU);
        half3 detail = col - blur;
        // Kurangi sharpening di tepi ekstrem agar tidak bergerigi
        half edgeDamp = 1.0h - smoothstep(0.20h, 0.60h, edgeContrast);
        col += detail * half(u.sharpen * 1.45) * edgeDamp;
    }

    // 3. Denoised MXAO & Wide ENB Bloom (4-tap bilinear tent filter dari half-res buffer)
    if (u.mxaoIntensity > 0.01f || u.bloomIntensity > 0.01f) {
        float2 halfTexel = texel * 1.5;
        half4 aux0 = aoTex.sample(s, uv + float2(-halfTexel.x, -halfTexel.y));
        half4 aux1 = aoTex.sample(s, uv + float2( halfTexel.x, -halfTexel.y));
        half4 aux2 = aoTex.sample(s, uv + float2(-halfTexel.x,  halfTexel.y));
        half4 aux3 = aoTex.sample(s, uv + float2( halfTexel.x,  halfTexel.y));
        half4 auxSmooth = 0.25h * (aux0 + aux1 + aux2 + aux3);

        if (u.mxaoIntensity > 0.01f) {
            // Lindungi area langit sangat terang dari AO berlebih
            half skyProtect = 1.0h - smoothstep(0.75h, 0.95h, lC);
            half finalAO = mix(1.0h, auxSmooth.r, 0.85h * skyProtect);
            col *= finalAO;
        }

        if (u.bloomIntensity > 0.01f) {
            half3 glow = auxSmooth.gba;
            // Screen-like soft glow agar highlight tidak pecah
            col += glow * half(u.bloomIntensity * 0.65) * (1.0h - col * 0.35h);
        }
    }

    // 4. ReShade Technicolor 2 (3-Strip Film Color Matrix)
    if (u.technicolor > 0.01f) {
        half3 rMat = half3(1.05h, -0.04h, -0.02h);
        half3 gMat = half3(-0.03h, 1.06h, -0.03h);
        half3 bMat = half3(-0.02h, -0.04h, 1.08h);
        half3 techCol = half3(dot(col, rMat), dot(col, gMat), dot(col, bMat));
        // Tambahan kedalaman midtone khas Technicolor 2
        techCol = techCol - (half3(1.0h) - techCol) * techCol * 0.14h;
        col = mix(col, saturate(techCol), half(u.technicolor * 0.55));
    }

    // 5. PC ENB Color Grading (Vibrance + Contrast + Filmic S-Curve)
    half lum = getLuma(col);
    half maxC = max(col.r, max(col.g, col.b));
    half minC = min(col.r, min(col.g, col.b));
    half curSat = maxC - minC;
    // Vibrance: menaikkan warna pudar tanpa membuat warna cerah pecah
    half dynSat = half(u.saturation) + (1.0h - curSat) * (half(u.saturation) - 1.0h) * 0.35h;
    col = mix(half3(lum), col, max(0.0h, dynSat));

    // Contrast & Filmic Tone Curve
    col = (col - 0.5h) * half(u.contrast) + 0.5h;
    col = saturate(col);
    // Subtle Filmic S-curve untuk kedalaman bayangan ala ENB
    col = mix(col, col * col * (3.0h - 2.0h * col), 0.18h);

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
    if (!g_shaderEnabled || !cmdBuf || !drawable) return;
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
            g_mxaoIntensity, g_mxaoRadius, g_bloomIntensity, g_sharpen,
            g_contrast, g_saturation, g_technicolor, (float)w, (float)h,
            g_ovActive ? 1.0f : 0.0f, g_ovX, g_ovY, g_ovW, g_ovH, 0.0f, 0.0f
        };

        // Jalankan Half-Res Pass jika MXAO atau Bloom aktif
        if (g_mxaoIntensity > 0.01f || g_bloomIntensity > 0.01f) {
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
