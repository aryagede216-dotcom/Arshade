#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// Master Toggle 1: MXAO & Filmic Color
static bool  g_mxaoMasterEnabled  = false;
static bool  g_mxaoEnabled        = true;
static float g_mxaoIntensity      = 1.15f;
static float g_mxaoRadius         = 0.85f;
static float g_roadClean          = 0.90f; // Pelindung agar jalanan tetap bersih dari noda AO

static bool  g_outlineEnabled     = false;
static float g_outlineIntensity   = 0.45f;

// Master Toggle 2: Dedicated HDR Bloom
static bool  g_bloomEnabled       = false;
static float g_bloomIntensity     = 0.42f;
static float g_bloomThreshold     = 0.68f;
static float g_bloomRadius        = 1.15f;
static float g_bloomWarmth        = 0.35f;

// Color & Detail Grading
static float g_sharpen            = 0.18f;
static float g_contrast           = 1.03f;
static float g_vibrance           = 0.30f;
static float g_warmth             = 0.22f;
static int   g_presetMode         = 0; // 0: ARShade Photo Match, 1: SkyGfx PS2, 2: SA_DirectX

// Area pengecualian jendela menu ImGui
static bool  g_ovActive           = false;
static float g_ovX                = 0.0f;
static float g_ovY                = 0.0f;
static float g_ovW                = 0.0f;
static float g_ovH                = 0.0f;

static char  g_amlDebugBuf[128]   = "Metal MXAO + Bloom: SIAP";

// 24 float = 96 byte (aligned 16-byte untuk Metal buffer)
struct ShaderUniforms {
    float mxaoMasterEnabled;
    float mxaoEnabled;
    float mxaoIntensity;
    float mxaoRadius;

    float roadClean;
    float outlineEnabled;
    float outlineIntensity;
    float bloomEnabled;

    float bloomIntensity;
    float bloomThreshold;
    float bloomRadius;
    float bloomWarmth;

    float sharpen;
    float contrast;
    float vibrance;
    float warmth;

    float presetMode;
    float resX;
    float resY;
    float ovActive;

    float ovX;
    float ovY;
    float ovW;
    float ovH;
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
    float mxaoMasterEnabled;
    float mxaoEnabled;
    float mxaoIntensity;
    float mxaoRadius;

    float roadClean;
    float outlineEnabled;
    float outlineIntensity;
    float bloomEnabled;

    float bloomIntensity;
    float bloomThreshold;
    float bloomRadius;
    float bloomWarmth;

    float sharpen;
    float contrast;
    float vibrance;
    float warmth;

    float presetMode;
    float resX;
    float resY;
    float ovActive;

    float ovX;
    float ovY;
    float ovW;
    float ovH;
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

inline half getDepthProxy(half3 c) {
    half l = getLuma(c);
    half skyBias = max(0.0h, c.b - c.r) * 0.14h;
    return l + skyBias;
}

inline float ign(float2 p) {
    return fract(52.9829189f * fract(dot(p, float2(0.06711056f, 0.00583715f))));
}

inline bool isInImGuiRect(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5f || u.ovW <= 0.005f || u.ovH <= 0.005f) return false;
    return (uv.x >= u.ovX && uv.x <= (u.ovX + u.ovW) &&
            uv.y >= u.ovY && uv.y <= (u.ovY + u.ovH));
}

constant float2 kPairDirs[6] = {
    float2( 1.000,  0.000),
    float2( 0.500,  0.866),
    float2(-0.500,  0.866),
    float2( 0.866,  0.500),
    float2( 0.000,  1.000),
    float2(-0.866,  0.500)
};

constant float kPairRings[6] = {
    0.25, 0.38, 0.52, 0.68, 0.84, 1.00
};

// Half-Resolution Pass:
// R = Tight Contact MXAO (Anti-Road-Stain) | GBA = Soft HDR Bloom Scatter (* 0.5)
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;

    if (isInImGuiRect(uv, u)) {
        return half4(1.0h, 0.0h, 0.0h, 0.0h);
    }

    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half3 c0 = colorTex.sample(s, uv).rgb;
    half3 cL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
    half3 cR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
    half3 cD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
    half3 cU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;

    half3 smoothCenter = (c0 * 2.0h + cL + cR + cD + cU) * (1.0h / 6.0h);
    half z0 = getDepthProxy(smoothCenter);

    // Deteksi apakah piksel adalah permukaan aspal/jalanan datar di bagian bawah layar
    half sat0 = max(c0.r, max(c0.g, c0.b)) - min(c0.r, min(c0.g, c0.b));
    half localVar = abs(getLuma(cL) - getLuma(cR)) + abs(getLuma(cD) - getLuma(cU));
    half isLowerScreen = smoothstep(0.48h, 0.66h, half(uv.y));
    half isFlatAsphalt = isLowerScreen * (1.0h - smoothstep(0.08h, 0.22h, sat0)) * (1.0h - smoothstep(0.05h, 0.16h, localVar));
    half roadMask = 1.0h - (isFlatAsphalt * clamp(half(u.roadClean), 0.0h, 1.0h));

    float angle = ign(in.position.xy) * 6.2831853f;
    float sA = sin(angle);
    float cA = cos(angle);

    bool doAO    = (u.mxaoMasterEnabled > 0.5f && u.mxaoEnabled > 0.5f && u.mxaoIntensity > 0.01f && uv.y > 0.04 && roadMask > 0.02h);
    bool doBloom = (u.bloomEnabled > 0.5f && u.bloomIntensity > 0.01f);

    // --- 1. Tight Contact-Only MXAO (Karakter & Sudut Bangunan, Bebas Noda Jalan) ---
    half ao = 1.0h;
    if (doAO) {
        // Radius rapat (maks ~6.5px di 1080p) agar menempel pada lipatan & tepi objek
        float aoRad = max(1.5, u.mxaoRadius * 6.8 * (u.resY / 1080.0));
        half occSum = 0.0h;
        half weightSum = 0.0h;

        for (int i = 0; i < 6; i++) {
            float2 dir = kPairDirs[i];
            float2 rotDir = float2(dir.x * cA - dir.y * sA, dir.x * sA + dir.y * cA);
            float2 offset = rotDir * texel * (aoRad * kPairRings[i]);

            half3 s1 = colorTex.sample(s, clamp(uv + offset, float2(0.002), float2(0.998))).rgb;
            half3 s2 = colorTex.sample(s, clamp(uv - offset, float2(0.002), float2(0.998))).rgb;

            half dz1 = getDepthProxy(s1) - z0;
            half dz2 = getDepthProxy(s2) - z0;

            // Tolak lompatan kedalaman terlalu jauh agar objek latar tidak mengotori jalan di depannya
            half valid1 = 1.0h - smoothstep(0.14h, 0.26h, abs(dz1));
            half valid2 = 1.0h - smoothstep(0.14h, 0.26h, abs(dz2));

            half vDz1 = dz1 * valid1;
            half vDz2 = dz2 * valid2;

            // Tolak gradien linear datar (cahaya matahari di aspal: vDz1 ≈ -vDz2)
            half netRise = max(0.0h, vDz1 + vDz2);
            half pocketConcavity = max(0.0h, min(vDz1, vDz2)) * 1.65h;
            half horizonOcc = smoothstep(0.035h, 0.22h, netRise + pocketConcavity);

            half falloff = half(1.20f - kPairRings[i] * 0.65f);
            occSum += horizonOcc * falloff;
            weightSum += falloff;
        }

        half rawAO = occSum / max(weightSum, 0.001h);
        rawAO = pow(saturate(rawAO * 1.40h), 1.30h);
        ao = 1.0h - saturate(rawAO * half(u.mxaoIntensity * 0.92f) * roadMask);
    }

    // --- 2. Dedicated Soft-Knee HDR Bloom ---
    half3 bloomScatter = half3(0.0h);
    if (doBloom) {
        float bloomRad = max(3.0, u.bloomRadius * 9.5 * (u.resY / 1080.0));
        half kneeStart = clamp(half(u.bloomThreshold), 0.35h, 0.92h);

        for (int i = 0; i < 6; i++) {
            float2 dir = kPairDirs[i];
            float2 rotDir = float2(dir.x * cA - dir.y * sA, dir.x * sA + dir.y * cA);
            float2 offset = rotDir * texel * (bloomRad * (0.35 + 0.65 * kPairRings[i]));

            half3 b1 = colorTex.sample(s, clamp(uv + offset, float2(0.002), float2(0.998))).rgb;
            half3 b2 = colorTex.sample(s, clamp(uv - offset, float2(0.002), float2(0.998))).rgb;

            half l1 = getLuma(b1);
            half l2 = getLuma(b2);

            half k1 = smoothstep(kneeStart, 0.99h, l1);
            half k2 = smoothstep(kneeStart, 0.99h, l2);

            bloomScatter += (b1 * (k1 * k1) + b2 * (k2 * k2));
        }
        bloomScatter *= (0.5h / 12.0h); // Scale 0.5x agar muat di RGBA8Unorm
    }

    return half4(ao, bloomScatter.r, bloomScatter.g, bloomScatter.b);
}

// Full-Resolution Composite Pass:
// Single 3x3 Neighborhood -> AA + RCAS + Optional Outline + Edge-Aware MXAO + Bloom + Filmic Grade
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

    bool mxaoMaster = (u.mxaoMasterEnabled > 0.5f);

    // 1. Directional Subpixel Anti-Aliasing
    if (mxaoMaster && edgeContrast > 0.14h) {
        half edgeH = abs((lNW + lNE) - (lSW + lSE)) + 2.0h * abs(lU - lD);
        half edgeV = abs((lNW + lSW) - (lNE + lSE)) + 2.0h * abs(lL - lR);
        bool isHoriz = (edgeH >= edgeV);

        float2 subOffset = isHoriz ? float2(0.0, texel.y * 0.42) : float2(texel.x * 0.42, 0.0);
        half3 subA = colorTex.sample(s, uv + subOffset).rgb;
        half3 subB = colorTex.sample(s, uv - subOffset).rgb;
        half3 tent = (2.0h * (nL + nR + nD + nU) + (nNW + nNE + nSW + nSE)) * (1.0h / 12.0h);
        half3 aaTarget = mix(0.5h * (subA + subB), tent, 0.35h);

        half aaStrength = smoothstep(0.14h, 0.48h, edgeContrast) * 0.42h;
        col = mix(col, aaTarget, aaStrength);
    }

    // 2. Gentle RCAS Sharpening
    if (mxaoMaster && u.sharpen > 0.01f) {
        half rcasMin = min(lC, min(min(lL, lR), min(lD, lU)));
        half rcasMax = max(lC, max(max(lL, lR), max(lD, lU)));
        half amp = sqrt(saturate(min(rcasMin, 1.0h - rcasMax) / max(0.001h, rcasMax)));

        half brightDamp = 1.0h - smoothstep(0.62h, 0.92h, lC);
        half weight = -amp * clamp(half(u.sharpen) * 0.15h * brightDamp, 0.0h, 0.22h);
        col = saturate((col + (nL + nR + nD + nU) * weight) / (1.0h + 4.0h * weight));
    }

    // 3. Optional Silhouette Outline
    if (mxaoMaster && u.outlineEnabled > 0.5f && u.outlineIntensity > 0.01f) {
        half3 sx = (nNE + 2.0h * nR + nSE) - (nNW + 2.0h * nL + nSW);
        half3 sy = (nSW + 2.0h * nD + nSE) - (nNW + 2.0h * nU + nNE);
        half edgeLuma = length(half2(getLuma(sx), getLuma(sy))) * 0.25h;
        half contour = smoothstep(0.18h, 0.38h, edgeLuma);
        half skyGuard = 1.0h - smoothstep(0.75h, 0.92h, lC);
        col *= (1.0h - contour * skyGuard * clamp(half(u.outlineIntensity) * 0.75h, 0.0h, 0.85h));
    }

    // 4. Edge-Aware Contact MXAO & Dedicated HDR Bloom
    bool hasAO    = (mxaoMaster && u.mxaoEnabled > 0.5f && u.mxaoIntensity > 0.01f);
    bool hasBloom = (u.bloomEnabled > 0.5f && u.bloomIntensity > 0.01f);

    if (hasAO || hasBloom) {
        float2 halfTexel = texel * 1.15;
        half4 aux0 = aoTex.sample(s, uv + float2(-halfTexel.x, -halfTexel.y));
        half4 aux1 = aoTex.sample(s, uv + float2( halfTexel.x, -halfTexel.y));
        half4 aux2 = aoTex.sample(s, uv + float2(-halfTexel.x,  halfTexel.y));
        half4 aux3 = aoTex.sample(s, uv + float2( halfTexel.x,  halfTexel.y));

        if (hasAO) {
            half w0 = exp(-abs(lNW - lC) * 18.0h);
            half w1 = exp(-abs(lNE - lC) * 18.0h);
            half w2 = exp(-abs(lSW - lC) * 18.0h);
            half w3 = exp(-abs(lSE - lC) * 18.0h);
            half wTot = max(w0 + w1 + w2 + w3, 0.001h);

            half bilateralAO = (aux0.r * w0 + aux1.r * w1 + aux2.r * w2 + aux3.r * w3) / wTot;
            half skyProtect = 1.0h - smoothstep(0.74h, 0.92h, lC);
            col *= mix(1.0h, bilateralAO, 0.94h * skyProtect);
        }

        if (hasBloom) {
            half3 glow = 0.5h * (aux0.gba + aux1.gba + aux2.gba + aux3.gba);
            half bWarm = half(u.bloomWarmth);
            half3 warmTint = half3(1.0h + bWarm * 0.22h, 1.0h + bWarm * 0.08h, 1.0h - bWarm * 0.14h);
            glow *= warmTint;

            half3 headroom = saturate(1.0h - col);
            col += glow * half(u.bloomIntensity * 0.85f) * (headroom * 0.82h + 0.18h);
        }
    }

    // 5. Filmic Color & Atmosphere (Adem & Natural)
    if (mxaoMaster) {
        half lum = getLuma(col);
        half sat = max(col.r, max(col.g, col.b)) - min(col.r, min(col.g, col.b));

        half vibBoost = 1.0h + half(u.vibrance) * (1.0h - sat) * 0.85h;
        col = mix(half3(lum), col, clamp(vibBoost, 0.5h, 1.45h));

        int mode = int(u.presetMode + 0.5f);
        half warm = half(u.warmth);
        half midMask = smoothstep(0.15h, 0.55h, lum) * (1.0h - smoothstep(0.65h, 0.95h, lum));

        if (mode == 1) {
            // SkyGfx PS2: Radiosity sore hangat
            half3 shadowTint = half3(0.010h, 0.008h, 0.018h) * (1.0h - smoothstep(0.0h, 0.48h, lum));
            col = col * half3(1.03h + warm * 0.09h * midMask,
                              1.00h + warm * 0.03h * midMask,
                              0.94h - warm * 0.04h * midMask) + shadowTint;
        } else if (mode == 2) {
            // SA_DirectX: Siang bersih & atmosfer langit jernih
            half skyBlueMask = smoothstep(0.06h, 0.35h, col.b - max(col.r, col.g));
            col = col * half3(0.99h + warm * 0.04h * midMask,
                              1.00h + warm * 0.02h * midMask,
                              1.02h + 0.04h * skyBlueMask);
        } else {
            // ARShade Photo Match: Contact MXAO tegas + nuansa cahaya lembut
            col.r *= (1.0h + warm * 0.08h * midMask);
            col.g *= (1.0h + warm * 0.03h * midMask);
            col.b *= (1.0h - warm * 0.02h * midMask + warm * 0.02h * (1.0h - midMask));
        }

        col = saturate((col - 0.5h) * half(u.contrast) + 0.5h);
    }

    // 6. Highlight Roll-Off (Anti-Silau)
    half finalLum = getLuma(col);
    if (finalLum > 0.72h) {
        half over = finalLum - 0.72h;
        half compressedLum = 0.72h + (over / (1.0h + over * 1.05h));
        col *= (compressedLum / max(finalLum, 0.001h));
    }

    // 7. Micro-Debanding Dither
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

        NSUInteger hw = (w / 2 > 1) ? (w / 2) : 1;
        NSUInteger hh = (h / 2 > 1) ? (h / 2) : 1;
        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:hw height:hh mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }
    return true;
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    if ((!g_mxaoMasterEnabled && !g_bloomEnabled) || !cmdBuf || !drawable) return;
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
            g_mxaoMasterEnabled ? 1.0f : 0.0f,
            g_mxaoEnabled ? 1.0f : 0.0f,
            g_mxaoIntensity,
            g_mxaoRadius,

            g_roadClean,
            g_outlineEnabled ? 1.0f : 0.0f,
            g_outlineIntensity,
            g_bloomEnabled ? 1.0f : 0.0f,

            g_bloomIntensity,
            g_bloomThreshold,
            g_bloomRadius,
            g_bloomWarmth,

            g_sharpen,
            g_contrast,
            g_vibrance,
            g_warmth,

            (float)g_presetMode,
            (float)w,
            (float)h,
            g_ovActive ? 1.0f : 0.0f,

            g_ovX,
            g_ovY,
            g_ovW,
            g_ovH
        };

        bool needHalfRes = (g_mxaoMasterEnabled && g_mxaoEnabled && g_mxaoIntensity > 0.01f) ||
                           (g_bloomEnabled && g_bloomIntensity > 0.01f);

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
    // MXAO & Master Exports
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)      { g_mxaoMasterEnabled = enabled; }
    __attribute__((visibility("default"))) void SetAMLEnabled(bool enabled)       { g_mxaoMasterEnabled = enabled; }
    __attribute__((visibility("default"))) void SetMXAOEnabled(bool enabled)      { g_mxaoEnabled = enabled; }
    __attribute__((visibility("default"))) void SetMXAOIntensity(float v)       { g_mxaoIntensity = v; }
    __attribute__((visibility("default"))) void SetMXAORadius(float v)          { g_mxaoRadius = v; }
    __attribute__((visibility("default"))) void SetRoadClean(float v)             { g_roadClean = v; }

    __attribute__((visibility("default"))) void SetOutlineEnabled(bool enabled)   { g_outlineEnabled = enabled; }
    __attribute__((visibility("default"))) void SetOutlineIntensity(float v)    { g_outlineIntensity = v; }

    // Dedicated Bloom Exports
    __attribute__((visibility("default"))) void SetBloomEnabled(bool enabled)     { g_bloomEnabled = enabled; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float v)      { g_bloomIntensity = v; }
    __attribute__((visibility("default"))) void SetBloomThreshold(float v)      { g_bloomThreshold = v; }
    __attribute__((visibility("default"))) void SetBloomRadius(float v)         { g_bloomRadius = v; }
    __attribute__((visibility("default"))) void SetBloomWarmth(float v)         { g_bloomWarmth = v; }

    // Color & Detail Exports
    __attribute__((visibility("default"))) void SetSharpen(float v)             { g_sharpen = v; }
    __attribute__((visibility("default"))) void SetContrast(float v)            { g_contrast = v; }
    __attribute__((visibility("default"))) void SetAMLVibrance(float v)         { g_vibrance = v; }
    __attribute__((visibility("default"))) void SetAMLWarmth(float v)           { g_warmth = v; }
    __attribute__((visibility("default"))) void SetColorPresetMode(int mode)      { g_presetMode = mode; }

    __attribute__((visibility("default"))) void SetOverlayRect(bool a, float x, float y, float w, float h) {
        g_ovActive = a; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }

    __attribute__((visibility("default"))) const char* GetAMLDebugInfo(void) {
        const char *modeName = (g_presetMode == 1) ? "SkyGfx PS2" : ((g_presetMode == 2) ? "SA_DirectX" : "ARShade MXAO");
        snprintf(g_amlDebugBuf, sizeof(g_amlDebugBuf), "Metal: %s | %s | Bloom: %s",
                 g_mtlDevice ? "AKTIF" : "INIT",
                 modeName,
                 g_bloomEnabled ? "ON" : "OFF");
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
