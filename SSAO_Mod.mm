#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>
#include <time.h>

// ============================================================================
// State & Uniforms (Default Master OFF saat login)
// ============================================================================
static bool  g_shaderEnabled       = false;
static float g_aoIntensity         = 1.10f;
static float g_aoRadius            = 0.90f;
static float g_bloomIntensity      = 0.45f;
static float g_anamorphicIntensity = 0.00f;
static float g_godraysIntensity    = 0.00f;
static float g_sunX                = 0.50f;
static float g_sunY                = 0.20f;
static float g_sunVis              = 0.00f;
static float g_wetIntensity        = 0.00f;
static float g_caIntensity         = 0.00f;
static float g_grainIntensity      = 0.00f;
static float g_timeSec             = 0.00f;
static float g_levelsBlack         = 0.02f;
static float g_levelsWhite         = 0.98f;
static float g_ps2Intensity        = 0.00f;
static float g_gradingIntensity    = 0.60f;
static float g_saturation          = 1.06f;
static float g_vignette            = 0.20f;
static float g_sharpness           = 0.28f;
static float g_tonemap             = 0.30f;
static float g_motionBlur          = 0.35f;
static float g_velX                = 0.00f;
static float g_velY                = 0.00f;
static float g_speedFactor         = 0.00f;
static float g_fxaaStrength        = 0.75f;
static float g_colormodIntensity   = 0.60f;
static float g_colormodVibrance    = 0.30f;
static float g_colormodTemp        = 0.08f;

// Kamera 3D. CATATAN: g_camPosZ berisi TINGGI kamera di atas tanah (bukan Z absolut),
// dihitung oleh Lua, dipakai untuk memproyeksikan sinar layar ke bidang jalan.
static float g_camPosX = 0.0f, g_camPosY = 0.0f, g_camPosZ = 2.0f;
static float g_camFwdX = 0.0f, g_camFwdY = 1.0f, g_camFwdZ = 0.0f;
static float g_camUpX  = 0.0f, g_camUpY  = 0.0f, g_camUpZ  = 1.0f;

static volatile int g_drawnFrames = 0;
static int  g_lastW = 0;
static int  g_lastH = 0;
static char g_statusStr[64]    = "Siap";
static char g_debugBuffer[256] = "";

// 40 float = 160 byte (16-byte aligned untuk Metal constant buffer)
struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
    float anamorphicIntensity;
    float godraysIntensity;
    float sunX;
    float sunY;
    float sunVis;
    float wetIntensity;
    float caIntensity;
    float grainIntensity;
    float timeSec;
    float levelsBlack;
    float levelsWhite;
    float ps2Intensity;
    float gradingIntensity;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float motionBlur;
    float velX;
    float velY;
    float speedFactor;
    float fxaaStrength;
    float colormodIntensity;
    float colormodVibrance;
    float colormodTemp;
    float camPosX;
    float camPosY;
    float camPosZ;
    float camFwdX;
    float camFwdY;
    float camFwdZ;
    float camUpX;
    float camUpY;
    float camUpZ;
    float _pad0;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;
static double                     g_startTime    = 0.0;

// ============================================================================
// Metal Shader
// ============================================================================
static const char kMetalShaderCStr[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
    float anamorphicIntensity;
    float godraysIntensity;
    float sunX;
    float sunY;
    float sunVis;
    float wetIntensity;
    float caIntensity;
    float grainIntensity;
    float timeSec;
    float levelsBlack;
    float levelsWhite;
    float ps2Intensity;
    float gradingIntensity;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float motionBlur;
    float velX;
    float velY;
    float speedFactor;
    float fxaaStrength;
    float colormodIntensity;
    float colormodVibrance;
    float colormodTemp;
    float camPosX;
    float camPosY;
    float camPosZ;
    float camFwdX;
    float camFwdY;
    float camFwdZ;
    float camUpX;
    float camUpY;
    float camUpZ;
    float _pad0;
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
    return dot(c, half3(0.299h, 0.587h, 0.114h));
}

inline float ignNoise(float2 pos) {
    return fract(52.9829189 * fract(dot(pos, float2(0.06711056, 0.00583715))));
}

inline half3 acesFilm(half3 x) {
    return saturate((x * (2.51h * x + 0.03h)) / (x * (2.43h * x + 0.59h) + 0.14h));
}

// Deteksi tepi tajam teks/ikon HUD 1-piksel agar HUD tetap bersih
inline bool detectHUDCenter(texture2d<half> tex, sampler s, float2 uv, float2 texel, half cLuma) {
    half nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    half nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    half nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    half nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool horzStroke = (abs(nL - cLuma) > 0.58h && abs(nR - cLuma) > 0.58h);
    bool vertStroke = (abs(nD - cLuma) > 0.58h && abs(nU - cLuma) > 0.58h);
    half maxJump = max(max(abs(nL - cLuma), abs(nR - cLuma)), max(abs(nD - cLuma), abs(nU - cLuma)));
    return (horzStroke || vertStroke || maxJump > 0.72h);
}

// FXAA 3.11 Lite FP16
inline half3 applyFXAA(texture2d<half> tex, sampler s, float2 uv, float2 texel, half3 centerCol, float strength) {
    half lumaM  = getLuma(centerCol);
    half lumaNW = getLuma(tex.sample(s, uv + float2(-texel.x, -texel.y)).rgb);
    half lumaNE = getLuma(tex.sample(s, uv + float2( texel.x, -texel.y)).rgb);
    half lumaSW = getLuma(tex.sample(s, uv + float2(-texel.x,  texel.y)).rgb);
    half lumaSE = getLuma(tex.sample(s, uv + float2( texel.x,  texel.y)).rgb);

    half lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    half lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
    half lumaRange = lumaMax - lumaMin;

    if (lumaRange < max(0.0312h, lumaMax * 0.125h)) {
        return centerCol;
    }

    float2 dir;
    dir.x = -float((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y =  float((lumaNW + lumaSW) - (lumaNE + lumaSE));

    float dirReduce = max(float(lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 0.0078125);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, float2(-8.0), float2(8.0)) * texel;

    half3 rgbA = 0.5h * (
        tex.sample(s, clamp(uv + dir * (1.0 / 3.0 - 0.5), float2(0.001), float2(0.999))).rgb +
        tex.sample(s, clamp(uv + dir * (2.0 / 3.0 - 0.5), float2(0.001), float2(0.999))).rgb
    );

    half3 rgbB = rgbA * 0.5h + 0.25h * (
        tex.sample(s, clamp(uv + dir * -0.5, float2(0.001), float2(0.999))).rgb +
        tex.sample(s, clamp(uv + dir *  0.5, float2(0.001), float2(0.999))).rgb
    );

    half lumaB = getLuma(rgbB);
    half3 aaCol = (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
    return mix(centerCol, aaCol, half(saturate(strength)));
}

// ColorMod GTA SA PC
inline half3 applyColorMod(half3 col, float intensity, float vibrance, float temp) {
    half3 res = col;

    if (abs(vibrance) > 0.005) {
        half luma = getLuma(res);
        half maxC = max(res.r, max(res.g, res.b));
        half minC = min(res.r, min(res.g, res.b));
        half sat  = maxC - minC;
        res = mix(half3(luma), res, 1.0h + half(vibrance) * (1.0h - sat));
    }

    if (abs(temp) > 0.005) {
        half t = half(clamp(temp, -1.0, 1.0));
        half3 warmCool = half3(1.0h + 0.14h * t, 1.0h + 0.02h * t, 1.0h - 0.15h * t);
        half lumaBefore = getLuma(res);
        res *= warmCool;
        half lumaAfter = max(getLuma(res), 0.001h);
        res *= (lumaBefore / lumaAfter);
    }

    if (intensity > 0.005) {
        half k = half(saturate(intensity));
        half3 gammaCol = pow(max(res, half3(0.0001h)), half3(1.0h + 0.14h * k));
        half3 sCurve = gammaCol * gammaCol * (3.0h - 2.0h * gammaCol);
        half3 modCol = mix(gammaCol, sCurve, 0.38h * k);

        half l = getLuma(modCol);
        half3 splitTint = mix(half3(0.95h, 0.99h, 1.05h), half3(1.05h, 1.01h, 0.94h), smoothstep(0.2h, 0.8h, l));
        modCol *= mix(half3(1.0h), splitTint, 0.45h * k);
        res = mix(res, saturate(modCol), k);
    }

    return saturate(res);
}

// PASS 1: Ambient Occlusion layar (Half-Res). Memperdalam lipatan/sudut yang lebih gelap dari sekitarnya.
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half isHUD = detectHUDCenter(colorTex, s, uv, texel, centerLuma) ? 1.0h : 0.0h;
    if (isHUD > 0.5h || u.aoIntensity <= 0.01) {
        return half4(0.0h, centerLuma, isHUD, 1.0h);
    }

    float scale = max(u.resY, 1.0) / 1080.0;
    float baseRadius = max(4.0, u.aoRadius * 18.0 * scale);
    half normFactor = 1.0h / max(centerLuma + 0.16h, 0.24h);
    float angle0 = ignNoise(in.position.xy) * 6.2831853;

    half totalAO = 0.0h;
    for (int i = 0; i < 12; i++) {
        float fi = float(i);
        float r = sqrt((fi + 0.5) / 12.0);
        float th = fi * 2.3999632 + angle0;
        float2 offs = float2(cos(th), sin(th)) * r;
        float2 sUV = clamp(uv + offs * texel * baseRadius, float2(0.002), float2(0.998));

        half sLuma = getLuma(colorTex.sample(s, sUV).rgb);
        half diff = (sLuma - centerLuma) * normFactor;
        if (diff > 0.025h) {
            half w = smoothstep(0.025h, 0.48h, diff) * (1.0h - smoothstep(0.58h, 1.25h, diff));
            totalAO += w * half(1.0 - 0.5 * r);
        }
    }

    // Lebih kuat dari sebelumnya dan tidak lagi dimatikan di separuh atas layar (hanya langit paling atas diredam)
    totalAO = (totalAO / 12.0h) * half(u.aoIntensity * 1.55);
    half horizonFade = half(smoothstep(0.03, 0.20, uv.y));
    half occlusion = clamp(totalAO * horizonFade, 0.0h, 0.70h);
    return half4(occlusion, centerLuma, isHUD, 1.0h);
}

// PASS 2: Komposit Utama
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float aspect = u.resX / max(u.resY, 1.0);
    float scale = max(u.resY, 1.0) / 1080.0;

    half4 base = colorTex.sample(s, uv);
    half baseLuma = getLuma(base.rgb);
    bool useAO = (u.aoIntensity > 0.01);

    half4 aoC = half4(0.0h);
    bool centerIsHUD = false;
    if (useAO) {
        aoC = aoTex.sample(s, uv);
        centerIsHUD = (aoC.b > 0.35h);
    } else {
        centerIsHUD = detectHUDCenter(colorTex, s, uv, texel, baseLuma);
    }

    if (centerIsHUD) return base;

    // 1. FXAA Anti-Aliasing
    half3 col = (u.fxaaStrength > 0.01)
              ? applyFXAA(colorTex, s, uv, texel, base.rgb, u.fxaaStrength)
              : base.rgb;
    float noise = ignNoise(in.position.xy);

    // 2. Chromatic Aberration: kanal merah dan biru bergeser berlawanan arah, makin besar ke tepi layar.
    //    Tidak lagi dimatikan di tepi kontras (justru di situ pinggiran warna terlihat); hanya diredam di tepi ekstrem.
    if (u.caIntensity > 0.005) {
        float2 radial = uv - 0.5;
        float r2 = dot(radial, radial);
        float speedBoost = 1.0 + u.speedFactor * 0.55;
        float caAmt = u.caIntensity * speedBoost * r2 * 0.020;
        if (caAmt > 0.0001) {
            float2 off = radial * caAmt;
            float2 uvR = clamp(uv + off, float2(0.002), float2(0.998));
            float2 uvB = clamp(uv - off, float2(0.002), float2(0.998));
            half3 cR = colorTex.sample(s, uvR).rgb;
            half3 cB = colorTex.sample(s, uvB).rgb;
            half wR = 1.0h - smoothstep(0.45h, 0.80h, abs(getLuma(cR) - baseLuma));
            half wB = 1.0h - smoothstep(0.45h, 0.80h, abs(getLuma(cB) - baseLuma));
            col.r = mix(col.r, cR.r, wR);
            col.b = mix(col.b, cB.b, wB);
        }
    }

    // 3. Smooth Camera & Speed Motion Blur
    if (u.motionBlur > 0.01) {
        float2 centerDir = uv - 0.5;
        float dist = length(centerDir);
        float radialMask = smoothstep(0.18, 0.88, dist);
        radialMask *= radialMask;

        float2 rawVec = float2(u.velX, u.velY) * 0.040
                      + centerDir * (u.speedFactor * 0.060 * radialMask);
        rawVec *= u.motionBlur;

        float rawLen = length(rawVec);
        float maxLen = 0.060;
        float compLen = (rawLen > 1e-5) ? (rawLen / (1.0 + rawLen / maxLen)) : 0.0;
        float2 blurVec = (rawLen > 1e-5) ? (rawVec * (compLen / rawLen)) : float2(0.0);

        if (compLen > 0.0012) {
            half3 mbAccum = col;
            half mbWeight = 1.0h;
            float jitter = noise - 0.5;

            for (int i = 1; i <= 8; i++) {
                float t = (float(i) + jitter * 0.70) / 8.5;
                float2 sUV = clamp(uv - blurVec * t, float2(0.002), float2(0.998));
                half3 sc = colorTex.sample(s, sUV).rgb;
                if (abs(getLuma(sc) - baseLuma) < 0.65h) {
                    half w = half(0.5 + 0.5 * cos(t * 3.14159265));
                    mbAccum += sc * w;
                    mbWeight += w;
                }
            }
            col = mbAccum / mbWeight;
        }
    }

    // 4. Bilateral Ambient Occlusion
    if (useAO) {
        constexpr float2 o4[4] = { float2(2.5, 0.0), float2(-2.5, 0.0), float2(0.0, 2.5), float2(0.0, -2.5) };
        half ao = aoC.r;
        half wsum = 1.0h;
        for (int i = 0; i < 4; i++) {
            half4 a = aoTex.sample(s, uv + o4[i] * texel);
            half w = (a.b > 0.35h) ? 0.0h : exp(-abs(a.g - aoC.g) * 14.0h);
            ao += a.r * w;
            wsum += w;
        }
        col *= (1.0h - ao / wsum);
    }

    // 5. Wet Asphalt Sheen: aspal basah + genangan yang memantulkan langit/bangunan.
    //    Sinar layar diproyeksikan ke bidang jalan memakai arah dan tinggi kamera 3D dari Lua,
    //    pantulan adalah cermin planar terhadap garis horizon yang dihitung dari kemiringan kamera.
    if (u.wetIntensity > 0.01) {
        float3 camFwd = normalize(float3(u.camFwdX, u.camFwdY, u.camFwdZ));
        float3 camRight = cross(camFwd, float3(u.camUpX, u.camUpY, u.camUpZ));
        float rLen = length(camRight);
        camRight = (rLen > 1e-4) ? (camRight / rLen) : float3(1.0, 0.0, 0.0);
        float3 camUp = cross(camRight, camFwd);

        constexpr float tanHalfFov = 0.62;
        float ndcX = (uv.x * 2.0 - 1.0) * aspect * tanHalfFov;
        float ndcY = (1.0 - uv.y * 2.0) * tanHalfFov;
        float3 rayDir = normalize(camFwd + camRight * ndcX + camUp * ndcY);

        float groundW = smoothstep(0.03, 0.09, -rayDir.z);
        if (groundW > 0.01) {
            float camH = clamp(u.camPosZ, 0.8, 30.0);
            float groundDist = camH / max(-rayDir.z, 0.03);
            float distFade = 1.0 - smoothstep(30.0, 90.0, groundDist);

            // Hanya aspal/beton abu-abu: bukan marka putih (terlalu terang) dan bukan rumput/tanah (berwarna)
            half3 bc = base.rgb;
            half maxC = max(bc.r, max(bc.g, bc.b));
            half minC = min(bc.r, min(bc.g, bc.b));
            half lowSat = 1.0h - smoothstep(0.16h, 0.36h, maxC - minC);
            half roadLuma = smoothstep(0.07h, 0.17h, baseLuma) * (1.0h - smoothstep(0.62h, 0.82h, baseLuma));
            float roadMask = float(lowSat * roadLuma) * groundW * distFade;

            if (roadMask > 0.01) {
                // Genangan terkunci pada koordinat dunia (tidak ikut bergeser saat kamera berputar)
                float2 wxy = float2(u.camPosX, u.camPosY) + rayDir.xy * groundDist;
                float n1 = sin(wxy.x * 0.21 + sin(wxy.y * 0.17) * 1.3);
                float n2 = sin(wxy.y * 0.19 - cos(wxy.x * 0.15) * 1.3);
                float n3 = sin((wxy.x + wxy.y) * 0.43);
                float field = (n1 + n2) * 0.35 + n3 * 0.15;
                float puddle = smoothstep(-0.10, 0.35, field);

                // Seluruh aspal lembap dan lebih gelap; genangan paling gelap
                float damp = roadMask * u.wetIntensity;
                col *= half(1.0 - saturate(damp * (0.16 + 0.16 * puddle)));

                // Garis horizon di layar dari kemiringan kamera, lalu cermin planar terhadapnya
                float fz = clamp(camFwd.z, -0.98, 0.98);
                float horizonY = 0.5 + (fz / sqrt(1.0 - fz * fz)) / (2.0 * tanHalfFov);
                float grazing = 1.0 - saturate(-rayDir.z);
                float fresnel = pow(grazing, 2.5);

                float2 ripple = float2(sin(wxy.y * 3.1 + u.timeSec * 1.4) * 0.0035,
                                       cos(wxy.x * 2.7 - u.timeSec * 1.1) * 0.0025);
                float2 rUV = float2(uv.x + ripple.x, 2.0 * horizonY - uv.y + ripple.y);
                float edgeFade = smoothstep(0.12, 0.22, rUV.y) * (1.0 - smoothstep(0.90, 0.98, rUV.y))
                               * smoothstep(0.0, 0.05, rUV.x) * (1.0 - smoothstep(0.95, 1.0, rUV.x));
                float reflAmt = damp * (0.10 + 0.90 * puddle) * (0.20 + 0.80 * fresnel) * edgeFade;

                if (reflAmt > 0.01) {
                    float2 rC = clamp(rUV, float2(0.02), float2(0.98));
                    // Jangan memantulkan HUD ke aspal
                    bool srcHUD = useAO ? (aoTex.sample(s, rC).b > 0.35h)
                                        : detectHUDCenter(colorTex, s, rC, texel, getLuma(colorTex.sample(s, rC).rgb));
                    if (!srcHUD) {
                        float bl = (3.0 + 9.0 * (1.0 - fresnel)) * scale;
                        half3 refl = 0.36h * colorTex.sample(s, rC).rgb
                                   + 0.16h * (colorTex.sample(s, clamp(rC + float2( bl,  bl * 0.6) * texel, float2(0.02), float2(0.98))).rgb
                                            + colorTex.sample(s, clamp(rC + float2(-bl,  bl * 0.6) * texel, float2(0.02), float2(0.98))).rgb
                                            + colorTex.sample(s, clamp(rC + float2( bl, -bl * 0.6) * texel, float2(0.02), float2(0.98))).rgb
                                            + colorTex.sample(s, clamp(rC + float2(-bl, -bl * 0.6) * texel, float2(0.02), float2(0.98))).rgb);
                        col = mix(col, refl * 1.08h, half(saturate(reflAmt)));
                    }
                }
            }
        }
    }

    // 6. Adaptive Sharpen: menajamkan detail tekstur; hanya tepi yang sangat kontras diredam agar tidak muncul halo
    if (u.sharpness > 0.01) {
        half3 nL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
        half3 nR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
        half3 nD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
        half3 nU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;
        half3 blur = 0.25h * (nL + nR + nD + nU);
        half edgeMag = abs(baseLuma - getLuma(blur));
        half edgeGuard = 1.0h - smoothstep(0.20h, 0.55h, edgeMag);
        half3 detail = clamp(base.rgb - blur, -0.14h, 0.14h);
        col += detail * half(u.sharpness * 1.25) * edgeGuard;
    }

    // 7. Bloom: pendar di sekitar sumber cahaya terang (12 tap, 3 cincin: 6, 15, 32 px).
    //    Langit/dinding terang yang luas diredam agar siang tidak berkabut; lampu kecil di area gelap menyala penuh.
    if (u.bloomIntensity > 0.01) {
        constexpr float2 dirs[4]  = { float2(1.0, 0.0), float2(-1.0, 0.0), float2(0.0, 1.0), float2(0.0, -1.0) };
        constexpr float2 rots[3]  = { float2(1.0, 0.0), float2(0.8660, 0.5), float2(0.5, 0.8660) };
        constexpr float radii[3]  = { 6.0, 15.0, 32.0 };
        constexpr float ringW[3]  = { 1.0, 0.85, 0.65 };
        half3 acc = half3(0.0h);
        half wsum = 0.0h;
        half lumaSum = 0.0h;
        for (int ring = 0; ring < 3; ring++) {
            float2 rt = rots[ring];
            half rw = half(ringW[ring]);
            for (int i = 0; i < 4; i++) {
                float2 d = dirs[i];
                float2 dd = float2(d.x * rt.x - d.y * rt.y, d.x * rt.y + d.y * rt.x);
                float2 tuv = clamp(uv + dd * (radii[ring] * scale) * texel, float2(0.002), float2(0.998));
                half3 c = colorTex.sample(s, tuv).rgb;
                half l = getLuma(c);
                acc += c * smoothstep(0.62h, 0.95h, l) * rw;
                wsum += rw;
                lumaSum += l;
            }
        }
        half avgL = lumaSum / 12.0h;
        half areaSuppress = 1.0h - 0.80h * smoothstep(0.50h, 0.80h, avgL);
        col += (acc / wsum) * half(u.bloomIntensity * 2.6) * areaSuppress;
    }

    // 8. Anamorphic Glare: garis kilau horizontal kebiruan dari titik terang KECIL (lampu).
    //    Langit dan dinding putih yang luas diabaikan (sebelumnya menutupi seluruh langit).
    if (u.anamorphicIntensity > 0.01) {
        constexpr float anamOffsets[10] = { -1.0, -0.78, -0.58, -0.40, -0.22, 0.22, 0.40, 0.58, 0.78, 1.0 };
        float streakW = 120.0 * scale;
        float jit = (noise - 0.5) * 0.10;
        half3 anamAcc = half3(0.0h);
        half lsum = 0.0h;
        for (int i = 0; i < 10; i++) {
            float o = anamOffsets[i] * (1.0 + jit);
            float2 sUV = clamp(float2(uv.x + o * streakW * texel.x, uv.y), float2(0.002), float2(0.998));
            half3 sc = colorTex.sample(s, sUV).rgb;
            half l = getLuma(sc);
            half w = half(1.0 - abs(anamOffsets[i]) * 0.65);
            anamAcc += sc * smoothstep(0.74h, 0.97h, l) * w;
            lsum += l;
        }
        half areaL = lsum / 10.0h;
        half spotOnly = 1.0h - 0.90h * smoothstep(0.40h, 0.70h, areaL);
        half3 anamTint = half3(0.80h, 0.92h, 1.15h);
        col += (anamAcc / 1.6h) * anamTint * half(u.anamorphicIntensity) * spotOnly;
    }

    // 9. God Rays: sinar dari arah matahari (posisi layar dikirim dari Lua). Hanya aktif jika matahari di depan kamera.
    if (u.godraysIntensity > 0.01 && u.sunVis > 0.01) {
        float2 sunPos = float2(u.sunX, u.sunY);
        float skyLimit = clamp(u.sunY + 0.22, 0.42, 0.72);
        float2 deltaUV = (sunPos - uv) * (0.60 / 12.0);
        float2 curUV = uv;
        float decay = 1.0;
        half3 rayAcc = half3(0.0h);
        for (int i = 0; i < 12; i++) {
            curUV += deltaUV * (0.80 + 0.40 * noise);
            float2 sUV = clamp(curUV, float2(0.002), float2(0.998));
            float skyW = 1.0 - smoothstep(skyLimit - 0.12, skyLimit, sUV.y);
            if (skyW > 0.01) {
                half3 sc = colorTex.sample(s, sUV).rgb;
                half sb = smoothstep(0.70h, 0.96h, getLuma(sc));
                rayAcc += sc * sb * half(skyW * decay);
            }
            decay *= 0.92;
        }
        float sunDistFade = 1.0 - smoothstep(0.20, 1.05, length((uv - sunPos) * float2(aspect * 0.55, 1.0)));
        half3 sunTint = half3(1.08h, 0.98h, 0.84h);
        col += (rayAcc / 7.0h) * sunTint * half(u.godraysIntensity * u.sunVis * sunDistFade * 1.4);
    }

    // 10. PS2 Classic Look: nuansa jingga keemasan + kabut hangat tipis di bayangan
    if (u.ps2Intensity > 0.01) {
        half p = half(saturate(u.ps2Intensity));
        half3 goldenTint = half3(1.12h, 0.99h, 0.80h);
        half l = getLuma(col);
        half3 warmHaze = mix(half3(1.02h, 0.98h, 0.92h), goldenTint, smoothstep(0.20h, 0.80h, l));
        half3 ps2Col = col * warmHaze;
        ps2Col += half3(0.050h, 0.032h, 0.006h) * (1.0h - l);
        ps2Col = mix(half3(getLuma(ps2Col)), ps2Col, 0.92h);
        col = mix(col, saturate(ps2Col), p);
    }

    // 11. Levels (Black & White Point)
    half blk = half(clamp(u.levelsBlack, 0.0, 0.35));
    half wht = half(clamp(u.levelsWhite, 0.65, 1.0));
    if (blk > 0.001h || wht < 0.999h) {
        col = saturate((col - blk) / max(wht - blk, 0.05h));
    }

    // 12. Filmic ACES Tonemap
    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.04h), half(saturate(u.tonemap)));
    }

    // 13. ColorMod GTA SA
    if (u.colormodIntensity > 0.005 || abs(u.colormodVibrance) > 0.005 || abs(u.colormodTemp) > 0.005) {
        col = applyColorMod(col, u.colormodIntensity, u.colormodVibrance, u.colormodTemp);
    }

    // 14. Color Grading
    if (u.gradingIntensity > 0.01) {
        half g = half(u.gradingIntensity);
        half3 graded = (col - 0.5h) * (1.0h + 0.16h * g) + 0.5h;
        half l = getLuma(col);
        half3 tint = mix(half3(0.96h, 1.0h, 1.04h), half3(1.04h, 1.0h, 0.95h), smoothstep(0.25h, 0.75h, l));
        graded *= mix(half3(1.0h), tint, saturate(0.45h * g));
        col = mix(col, saturate(graded), saturate(g * 0.75h));
    }

    // 15. Saturation, Vignette & Film Grain
    col = mix(half3(getLuma(col)), col, half(u.saturation));

    if (u.vignette > 0.01) {
        half d = half(length((uv - 0.5) * 1.4142));
        half v = smoothstep(0.38h, 1.0h, d);
        col *= 1.0h - half(u.vignette) * v * v * 0.65h;
    }

    if (u.grainIntensity > 0.005) {
        float gNoise = ignNoise(in.position.xy + fract(u.timeSec * 60.0) * 173.0) - 0.5;
        half midMask = 1.0h - smoothstep(0.65h, 1.0h, getLuma(col)) * 0.65h;
        col += half(gNoise * u.grainIntensity * 0.22) * midMask;
    } else {
        col += half((noise - 0.5) / 255.0);
    }

    return half4(saturate(col), base.a);
}
)METAL";

// ============================================================================
// Pipeline & Resource Setup
// ============================================================================
static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            snprintf(g_statusStr, sizeof(g_statusStr), "Shader gagal compile");
            if (err) NSLog(@"[ARshade] Shader error: %@", err);
            return false;
        }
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
    }

    Class tdCls = objc_getClass("MTLTextureDescriptor");
    if (!tdCls) return false;

    if (!g_mtlCopyTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h || g_mtlCopyTex.pixelFormat != format) {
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

    return (g_aoPipeline && g_compPipeline && g_mtlCopyTex && g_mtlAOTex);
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    if (!g_shaderEnabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
    if (!targetTex) return;

    NSUInteger w = targetTex.width;
    NSUInteger h = targetTex.height;
    g_lastW = (int)w;
    g_lastH = (int)h;

    if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h)) return;

    Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
    if (!rpdCls) return;

    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    double nowSec = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    if (g_startTime <= 0.0) g_startTime = nowSec;
    g_timeSec = (float)(nowSec - g_startTime);

    bool runAOPass = (g_aoIntensity > 0.01f);

    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    if (!blit) return;
    [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];

    ShaderUniforms u = {
        g_aoIntensity, g_aoRadius, g_bloomIntensity, g_anamorphicIntensity,
        g_godraysIntensity, g_sunX, g_sunY, g_sunVis,
        g_wetIntensity, g_caIntensity, g_grainIntensity, g_timeSec,
        g_levelsBlack, g_levelsWhite, g_ps2Intensity, g_gradingIntensity,
        (float)w, (float)h, g_saturation, g_vignette,
        g_sharpness, g_tonemap, g_motionBlur, g_velX,
        g_velY, g_speedFactor, g_fxaaStrength, g_colormodIntensity,
        g_colormodVibrance, g_colormodTemp, g_camPosX, g_camPosY,
        g_camPosZ, g_camFwdX, g_camFwdY, g_camFwdZ,
        g_camUpX, g_camUpY, g_camUpZ, 0.0f
    };

    if (runAOPass) {
        MTLRenderPassDescriptor *aoRPD = [rpdCls renderPassDescriptor];
        aoRPD.colorAttachments[0].texture = g_mtlAOTex;
        aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
        if (!aoEnc) return;
        [aoEnc setRenderPipelineState:g_aoPipeline];
        [aoEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [aoEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [aoEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [aoEnc endEncoding];
    }

    MTLRenderPassDescriptor *compRPD = [rpdCls renderPassDescriptor];
    compRPD.colorAttachments[0].texture = targetTex;
    compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
    if (!compEnc) return;
    [compEnc setRenderPipelineState:g_compPipeline];
    [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
    [compEnc setFragmentTexture:g_mtlAOTex atIndex:1];
    [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [compEnc endEncoding];

    g_drawnFrames++;
    snprintf(g_statusStr, sizeof(g_statusStr), runAOPass ? "Optimal (2-Pass)" : "Ringan (1-Pass)");
}

// ============================================================================
// C Exports & Metal Present Hooks
// ============================================================================
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)      { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val)       { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val)          { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float val)      { g_bloomIntensity = val; }
    __attribute__((visibility("default"))) void SetAnamorphicIntensity(float val) { g_anamorphicIntensity = val; }
    __attribute__((visibility("default"))) void SetGodRaysIntensity(float val)    { g_godraysIntensity = val; }
    __attribute__((visibility("default"))) void SetSunScreenPos(float x, float y, float vis) {
        g_sunX = x; g_sunY = y; g_sunVis = vis;
    }
    __attribute__((visibility("default"))) void SetWetIntensity(float val)        { g_wetIntensity = val; }
    __attribute__((visibility("default"))) void SetCAIntensity(float val)         { g_caIntensity = val; }
    __attribute__((visibility("default"))) void SetGrainIntensity(float val)      { g_grainIntensity = val; }
    __attribute__((visibility("default"))) void SetLevelsBlack(float val)         { g_levelsBlack = val; }
    __attribute__((visibility("default"))) void SetLevelsWhite(float val)         { g_levelsWhite = val; }
    __attribute__((visibility("default"))) void SetPS2Intensity(float val)        { g_ps2Intensity = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val)    { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) void SetSaturation(float val)          { g_saturation = val; }
    __attribute__((visibility("default"))) void SetVignette(float val)            { g_vignette = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val)           { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetTonemap(float val)             { g_tonemap = val; }
    __attribute__((visibility("default"))) void SetMotionBlur(float val)          { g_motionBlur = val; }
    __attribute__((visibility("default"))) void SetFXAAStrength(float val)        { g_fxaaStrength = val; }
    __attribute__((visibility("default"))) void SetColorModIntensity(float val)   { g_colormodIntensity = val; }
    __attribute__((visibility("default"))) void SetColorModVibrance(float val)    { g_colormodVibrance = val; }
    __attribute__((visibility("default"))) void SetColorModTemp(float val)        { g_colormodTemp = val; }
    __attribute__((visibility("default"))) void SetMotionVelocity(float vx, float vy, float speed) {
        g_velX = vx;
        g_velY = vy;
        g_speedFactor = speed;
    }
    // pz = tinggi kamera di atas tanah (bukan Z absolut), lihat catatan di bagian state.
    __attribute__((visibility("default"))) void SetCamera3DState(float px, float py, float pz,
                                                                 float fx, float fy, float fz,
                                                                 float ux, float uy, float uz) {
        g_camPosX = px; g_camPosY = py; g_camPosZ = pz;
        g_camFwdX = fx; g_camFwdY = fy; g_camFwdZ = fz;
        g_camUpX  = ux; g_camUpY  = uy; g_camUpZ  = uz;
    }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Draw:%d | %dx%d | %s",
                 g_drawnFrames, g_lastW, g_lastH, g_statusStr);
        return g_debugBuffer;
    }
}

static IMP orig_presentDrawable = NULL;
static IMP orig_presentDrawableAtTime = NULL;
static IMP orig_presentDrawableAfterMin = NULL;

static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
}
static void hooked_presentDrawableAtTime(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval time) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAtTime) ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAtTime)(self, _cmd, drawable, time);
}
static void hooked_presentDrawableAfterMin(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval dur) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAfterMin) ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAfterMin)(self, _cmd, drawable, dur);
}

__attribute__((constructor))
static void InitGraphicsHooks() {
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
                Method m1 = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                if (m1) { orig_presentDrawable = method_getImplementation(m1); method_setImplementation(m1, (IMP)hooked_presentDrawable); }
                Method m2 = class_getInstanceMethod(cbCls, @selector(presentDrawable:atTime:));
                if (m2) { orig_presentDrawableAtTime = method_getImplementation(m2); method_setImplementation(m2, (IMP)hooked_presentDrawableAtTime); }
                Method m3 = class_getInstanceMethod(cbCls, @selector(presentDrawable:afterMinimumDuration:));
                if (m3) { orig_presentDrawableAfterMin = method_getImplementation(m3); method_setImplementation(m3, (IMP)hooked_presentDrawableAfterMin); }
            }
        }
    }
}
