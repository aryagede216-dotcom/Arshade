#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// Kontrol SSAO_Mod
static bool  g_shaderEnabled    = false;
static float g_mxaoIntensity    = 1.35f;
static float g_mxaoRadius       = 1.15f;
static float g_bloomIntensity   = 0.60f;
static float g_sharpen          = 0.45f;
static float g_contrast         = 1.08f;
static float g_saturation       = 1.08f;
static float g_technicolor      = 0.45f;

// Kontrol AML Graphics & Color Preset
static bool  g_amlEnabled       = false;
static float g_amlVibrance      = 0.60f;
static float g_amlBloom         = 0.45f;
static float g_amlContrast      = 1.12f;
static float g_amlSharpen       = 0.40f;
static float g_amlWarmth        = 0.35f;
static int   g_presetMode       = 0; // 0: ARShade HD, 1: SkyGfx PS2, 2: SA_DirectX

// Area pengecualian jendela menu ImGui
static bool  g_ovActive         = false;
static float g_ovX              = 0.0f;
static float g_ovY              = 0.0f;
static float g_ovW              = 0.0f;
static float g_ovH              = 0.0f;

static char  g_amlDebugBuf[128] = "Metal HD: SIAP";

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
    float presetMode;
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
    float presetMode;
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

inline float ign(float2 p) {
    return fract(52.9829189f * fract(dot(p, float2(0.06711056f, 0.00583715f))));
}

inline bool isInImGuiRect(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5f || u.ovW <= 0.005f || u.ovH <= 0.005f) return false;
    return (uv.x >= u.ovX && uv.x <= (u.ovX + u.ovW) &&
            uv.y >= u.ovY && uv.y <= (u.ovY + u.ovH));
}

// Pola spiral 12-titik untuk MXAO & Bloom bebas noise
constant float2 kSpiral12[12] = {
    float2( 0.28,  0.00), float2(-0.28,  0.00),
    float2( 0.00,  0.28), float2( 0.00, -0.28),
    float2( 0.52,  0.52), float2(-0.52,  0.52),
    float2( 0.52, -0.52), float2(-0.52, -0.52),
    float2( 0.92,  0.24), float2(-0.92, -0.24),
    float2(-0.24,  0.92), float2( 0.24, -0.92)
};

// Half-Resolution Pass: 12-Tap Smooth MXAO (R) + Wide Radiosity Bloom (GBA)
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

    // Rotasi sampel per-piksel menggunakan Interleaved Gradient Noise agar bayangan halus tanpa bintik
    float angle = ign(in.position.xy) * 6.2831853f;
    float sA = sin(angle);
    float cA = cos(angle);

    // --- 1. 12-Tap Smooth MXAO ---
    half ao = 1.0h;
    if (u.ssaoEnabled > 0.5f && u.mxaoIntensity > 0.01f && uv.y > 0.02) {
        float rad = max(1.5, u.mxaoRadius * 14.5 * (u.resY / 1080.0));
        half occ = 0.0h;
        for (int i = 0; i < 12; i++) {
            float2 k = kSpiral12[i];
            float2 rotDir = float2(k.x * cA - k.y * sA, k.x * sA + k.y * cA);
            float2 sUV = clamp(uv + rotDir * texel * rad, float2(0.002), float2(0.998));
            half sLuma = getLuma(colorTex.sample(s, sUV).rgb);
            half diff = sLuma - centerLuma;
            if (diff > 0.007h && diff < 0.46h) {
                half weight = (i < 4) ? 1.20h : ((i < 8) ? 0.95h : 0.75h);
                occ += smoothstep(0.007h, 0.21h, diff) * weight;
            }
        }
        ao = 1.0h - saturate((occ / 11.5h) * half(u.mxaoIntensity * 1.15f));
    }

    // --- 2. HDR Soft-Knee & Radiosity Bloom ---
    half3 bloomSum = half3(0.0h);
    bool doSSAO = (u.ssaoEnabled > 0.5f && u.bloomIntensity > 0.01f);
    bool doAML  = (u.amlEnabled > 0.5f && u.amlBloom > 0.01f);

    if (doSSAO || doAML) {
        int mode = int(u.presetMode + 0.5f);
        float radiusMult = (mode == 1) ? 9.0 : (doAML ? 7.8 : 6.5);
        float bloomRad = radiusMult * (u.resY / 1080.0);
        half kneeStart = (mode == 1) ? 0.40h : (doAML ? 0.46h : 0.52h);

        for (int i = 0; i < 12; i++) {
            float2 k = kSpiral12[i];
            float2 rotDir = float2(k.x * cA - k.y * sA, k.x * sA + k.y * cA);
            float2 bUV = clamp(uv + rotDir * texel * bloomRad, float2(0.002), float2(0.998));
            half3 bCol = colorTex.sample(s, bUV).rgb;
            half bLum = getLuma(bCol);
            half knee = smoothstep(kneeStart, 0.92h, bLum);
            bloomSum += bCol * knee;
        }
        bloomSum *= (1.0h / 12.0h);
    }

    return half4(ao, bloomSum.r, bloomSum.g, bloomSum.b);
}

// Full-Resolution Composite Pass: Directional Edge AA + FidelityFX RCAS + MXAO + SkyGfx PS2 / SA_DirectX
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

    // Sample 8 tetangga sekitar (4 kardinal + 4 diagonal) untuk AA halus & RCAS HD
    half3 nL  = colorTex.sample(s, uv + float2(-texel.x,  0.0)).rgb;
    half3 nR  = colorTex.sample(s, uv + float2( texel.x,  0.0)).rgb;
    half3 nD  = colorTex.sample(s, uv + float2( 0.0, -texel.y)).rgb;
    half3 nU  = colorTex.sample(s, uv + float2( 0.0,  texel.y)).rgb;
    half3 nNW = colorTex.sample(s, uv + float2(-texel.x, -texel.y)).rgb;
    half3 nNE = colorTex.sample(s, uv + float2( texel.x, -texel.y)).rgb;
    half3 nSW = colorTex.sample(s, uv + float2(-texel.x,  texel.y)).rgb;
    half3 nSE = colorTex.sample(s, uv + float2( texel.x,  texel.y)).rgb;

    half lC  = getLuma(col);
    half lL  = getLuma(nL);
    half lR  = getLuma(nR);
    half lD  = getLuma(nD);
    half lU  = getLuma(nU);
    half lNW = getLuma(nNW);
    half lNE = getLuma(nNE);
    half lSW = getLuma(nSW);
    half lSE = getLuma(nSE);

    half lMin = min(lC, min(min(min(lL, lR), min(lD, lU)), min(min(lNW, lNE), min(lSW, lSE))));
    half lMax = max(lC, max(max(max(lL, lR), max(lD, lU)), max(max(lNW, lNE), max(lSW, lSE))));
    half edgeContrast = lMax - lMin;

    // 1. Directional Subpixel Anti-Aliasing (Menghaluskan tepi bergerigi poligon & kabel)
    if (edgeContrast > 0.12h) {
        half edgeH = abs((lNW + lNE) - (lSW + lSE)) + 2.0h * abs(lU - lD);
        half edgeV = abs((lNW + lSW) - (lNE + lSE)) + 2.0h * abs(lL - lR);
        bool isHoriz = (edgeH >= edgeV);

        float2 subOffset = isHoriz ? float2(0.0, texel.y * 0.45) : float2(texel.x * 0.45, 0.0);
        half3 subA = colorTex.sample(s, uv + subOffset).rgb;
        half3 subB = colorTex.sample(s, uv - subOffset).rgb;
        half3 tent = (2.0h * (nL + nR + nD + nU) + (nNW + nNE + nSW + nSE)) * (1.0h / 12.0h);
        half3 aaTarget = mix(0.5h * (subA + subB), tent, 0.35h);

        half aaStrength = smoothstep(0.12h, 0.48h, edgeContrast) * 0.46h;
        col = mix(col, aaTarget, aaStrength);
    }

    // 2. FidelityFX RCAS (Robust Contrast-Adaptive Sharpening untuk detail HD)
    float totalSharpen = 0.0f;
    if (u.ssaoEnabled > 0.5f) totalSharpen += u.sharpen;
    if (u.amlEnabled > 0.5f)  totalSharpen += u.amlSharpen;

    if (totalSharpen > 0.01f) {
        half rcasMin = min(lC, min(min(lL, lR), min(lD, lU)));
        half rcasMax = max(lC, max(max(lL, lR), max(lD, lU)));
        half peak = max(0.001h, rcasMax);
        half amp = saturate(min(rcasMin, 1.0h - rcasMax) / peak);
        amp = sqrt(amp);

        half weight = -amp * clamp(half(totalSharpen) * 0.24h, 0.0h, 0.45h);
        half3 rcasSum = nL + nR + nD + nU;
        col = saturate((col + rcasSum * weight) / (1.0h + 4.0h * weight));
    }

    // 3. Bilateral-Weighted MXAO & Wide Radiosity Bloom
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
            half finalAO = mix(1.0h, auxSmooth.r, 0.88h * skyProtect);
            col *= finalAO;
        }

        if (totalBloom > 0.01f) {
            half3 glow = auxSmooth.gba;
            int mode = int(u.presetMode + 0.5f);
            // SkyGfx PS2 memakai warm amber radiosity glow
            if (mode == 1) {
                glow *= half3(1.12h, 1.01h, 0.86h);
            }
            col += glow * half(totalBloom) * (1.0h - col * 0.30h);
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
        col = mix(col, col * col * (3.0h - 2.0h * col), 0.16h);
    }

    // 5. AML Mode & Preset Karakter Warna (ARShade HD / SkyGfx PS2 / SA_DirectX)
    if (u.amlEnabled > 0.5f) {
        half lumAml = getLuma(col);
        half maxAml = max(col.r, max(col.g, col.b));
        half minAml = min(col.r, min(col.g, col.b));
        half satAml = maxAml - minAml;
        half vibBoost = 1.0h + half(u.amlVibrance) * (1.0h - satAml);
        col = mix(half3(lumAml), col, max(0.0h, vibBoost));

        int mode = int(u.presetMode + 0.5f);
        half warm = half(u.amlWarmth);
        half sunMask = smoothstep(0.18h, 0.85h, lumAml);

        if (mode == 1) {
            // --- PRESET SKYGFX PS2: Hangat keemasan klasik PS2 & bayangan violet-teal halus ---
            half3 shadowLift = half3(0.016h, 0.012h, 0.028h) * (1.0h - sunMask);
            col = col * half3(1.06h + warm * 0.14h * sunMask,
                              1.01h + warm * 0.04h * sunMask,
                              0.91h - warm * 0.06h * sunMask) + shadowLift;
            col = (col - 0.5h) * half(u.amlContrast) + 0.5h;
            col = saturate(col);
            // Soft PS2 Dual-Pass Gamma Curve
            col = pow(col, half3(0.95h, 0.97h, 1.02h));
        } else if (mode == 2) {
            // --- PRESET SA_DIRECTX: Siang hari cerah HD, langit biru sejuk, & kontras ENB tajam ---
            col *= 1.05h;
            half skyWeight = smoothstep(0.35h, 0.92h, col.b - col.r * 0.45h);
            col = col * half3(0.97h + warm * 0.08h * sunMask,
                              1.00h + warm * 0.03h * sunMask,
                              1.05h + 0.06h * skyWeight);
            col = (col - 0.5h) * half(u.amlContrast) + 0.5h;
            col = saturate(col);
            half3 acesDX = (col * (2.51h * col + 0.03h)) / (col * (2.43h * col + 0.59h) + 0.14h);
            col = mix(col, acesDX, 0.28h);
        } else {
            // --- PRESET ARSHADE ULTRA HD: Warna seimbang & natural ---
            col.r *= (1.0h + warm * 0.14h * sunMask);
            col.g *= (1.0h + warm * 0.04h * sunMask);
            col.b *= (1.0h - warm * 0.04h * sunMask + warm * 0.03h * (1.0h - sunMask));
            col = (col - 0.5h) * half(u.amlContrast) + 0.5h;
            col = saturate(col);
            half3 aces = (col * (2.51h * col + 0.03h)) / (col * (2.43h * col + 0.59h) + 0.14h);
            col = mix(col, aces, 0.22h);
        }
    }

    // 6. Micro-Debanding Dither (Menghilangkan garis gradasi 8-bit pada langit GTA SA)
    half dither = half((ign(in.position.xy) - 0.5f) * (1.0f / 255.0f));
    col = saturate(col + dither);

    return half4(col, base.a);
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
            g_amlSharpen, g_amlWarmth, (float)g_presetMode, (float)w,
            (float)h, g_ovActive ? 1.0f : 0.0f, g_ovX, g_ovY,
            g_ovW, g_ovH, 0.0f, 0.0f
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

    // Ekspor fungsi AML Graphics & Color Preset
    __attribute__((visibility("default"))) void SetAMLEnabled(bool enabled)    { g_amlEnabled = enabled; }
    __attribute__((visibility("default"))) void SetAMLVibrance(float v)      { g_amlVibrance = v; }
    __attribute__((visibility("default"))) void SetAMLBloom(float v)         { g_amlBloom = v; }
    __attribute__((visibility("default"))) void SetAMLContrast(float v)      { g_amlContrast = v; }
    __attribute__((visibility("default"))) void SetAMLSharpen(float v)       { g_amlSharpen = v; }
    __attribute__((visibility("default"))) void SetAMLWarmth(float v)        { g_amlWarmth = v; }
    __attribute__((visibility("default"))) void SetColorPresetMode(int mode)   { g_presetMode = mode; }
    __attribute__((visibility("default"))) void SetAMLOverlayRect(bool a, float x, float y, float w, float h) {
        g_ovActive = a; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }
    __attribute__((visibility("default"))) const char* GetAMLDebugInfo(void) {
        const char *modeName = (g_presetMode == 1) ? "SkyGfx PS2" : ((g_presetMode == 2) ? "SA_DirectX" : "ARShade HD");
        snprintf(g_amlDebugBuf, sizeof(g_amlDebugBuf), "Metal HD: %s | Mode: %s | Res: %lux%lu",
                 g_mtlDevice ? "AKTIF" : "INIT",
                 modeName,
                 (unsigned long)g_mtlW, (unsigned long)g_mtlH);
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
