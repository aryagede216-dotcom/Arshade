#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <os/lock.h>
#include <dlfcn.h>
#include <stdio.h>

// ============================================================================
// State & Uniforms
// ============================================================================
static bool  g_shaderEnabled    = false;
static float g_aoIntensity      = 1.25f;
static float g_aoRadius         = 1.00f;
static float g_bloomIntensity   = 0.45f;
static float g_gradingIntensity = 0.60f;
static float g_saturation       = 1.06f;
static float g_vignette         = 0.20f;
static float g_sharpness        = 0.28f;
static float g_tonemap          = 0.30f;
static float g_motionBlur       = 0.35f;
static float g_velX             = 0.00f;
static float g_velY             = 0.00f;
static float g_speedFactor      = 0.00f;

static volatile int g_drawnFrames = 0;
static int  g_lastW   = 0;
static int  g_lastH   = 0;
static int  g_depthW  = 0;
static int  g_depthH  = 0;
static bool g_hasValidDepth = false;
static bool g_memorylessSkipped = false;
static char g_statusStr[64]    = "Siap";
static char g_debugBuffer[256] = "";

struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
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
    float hasDepth;
    float _pad0;
};

static id<MTLDevice>              g_mtlDevice        = nil;
static id<MTLRenderPipelineState> g_aoPipeline       = nil;
static id<MTLRenderPipelineState> g_compPipeline     = nil;
static MTLPixelFormat             g_mtlFormat        = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex       = nil;
static id<MTLTexture>             g_mtlAOTex         = nil;
static id<MTLTexture>             g_mtlDepthCopyTex  = nil;
static id<MTLTexture>             g_mtlDepthViewTex  = nil;
static id<MTLTexture>             g_mtlDummyDepthTex = nil;
static MTLPixelFormat             g_mtlDepthFormat   = MTLPixelFormatInvalid;
static NSUInteger                 g_mtlW             = 0;
static NSUInteger                 g_mtlH             = 0;

static os_unfair_lock g_depthLock = OS_UNFAIR_LOCK_INIT;
static uintptr_t g_activeCmdBufPtr       = 0;
static uintptr_t g_activeDepthEncoderPtr = 0;
static id<MTLTexture> g_activeDepthTex   = nil;

// ============================================================================
// Metal Shader (3D View-Space MXAO + Composite)
// ============================================================================
static const char kMetalShaderCStr[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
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
    float hasDepth;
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

inline float linearizeDepth(float d) {
    const float zNear = 0.40;
    const float zFar  = 450.0;
    float denom = max(zFar - d * (zFar - zNear), 0.0001);
    return (zNear * zFar) / denom;
}

inline float3 getViewPos(float2 uv, float rawDepth, float aspect) {
    float z = linearizeDepth(rawDepth);
    const float tanHalfFovY = 0.42;
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return float3(ndc.x * aspect * tanHalfFovY * z,
                  ndc.y * tanHalfFovY * z,
                  z);
}

inline bool isThinHUDStroke(texture2d<half> tex, sampler s, float2 uv, float2 texel, half cLuma) {
    half nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    half nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    half nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    half nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool horzLine = (abs(nL - cLuma) > 0.56h && abs(nR - cLuma) > 0.56h);
    bool vertLine = (abs(nD - cLuma) > 0.56h && abs(nU - cLuma) > 0.56h);
    half maxJump = max(max(abs(nL - cLuma), abs(nR - cLuma)), max(abs(nD - cLuma), abs(nU - cLuma)));
    return (horzLine || vertLine || maxJump > 0.74h);
}

fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          depth2d<float> depthTex [[texture(1)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    constexpr sampler ds(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);

    float2 uv = in.uv;
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float aspect = u.resX / max(u.resY, 1.0);

    half isHUD = isThinHUDStroke(colorTex, s, uv, texel, centerLuma) ? 1.0h : 0.0h;
    if (isHUD > 0.5h || u.aoIntensity <= 0.01) {
        return half4(0.0h, 1.0h, isHUD, 1.0h);
    }

    float angle0 = ignNoise(in.position.xy) * 6.2831853;

    if (u.hasDepth > 0.5) {
        float cDepth = depthTex.sample(ds, uv);
        float3 posC = getViewPos(uv, cDepth, aspect);

        if (cDepth >= 0.9996 || posC.z > 165.0) {
            return half4(0.0h, 1.0h, isHUD, 1.0h);
        }

        float dL = depthTex.sample(ds, clamp(uv + float2(-texel.x, 0.0), float2(0.001), float2(0.999)));
        float dR = depthTex.sample(ds, clamp(uv + float2( texel.x, 0.0), float2(0.001), float2(0.999)));
        float dU = depthTex.sample(ds, clamp(uv + float2(0.0, -texel.y), float2(0.001), float2(0.999)));
        float dD = depthTex.sample(ds, clamp(uv + float2(0.0,  texel.y), float2(0.001), float2(0.999)));

        float3 dPdx = (abs(dR - cDepth) < abs(cDepth - dL))
                      ? (getViewPos(uv + float2(texel.x, 0.0), dR, aspect) - posC)
                      : (posC - getViewPos(uv + float2(-texel.x, 0.0), dL, aspect));
        float3 dPdy = (abs(dU - cDepth) < abs(cDepth - dD))
                      ? (getViewPos(uv + float2(0.0, -texel.y), dU, aspect) - posC)
                      : (posC - getViewPos(uv + float2(0.0, texel.y), dD, aspect));

        float3 normal = normalize(cross(dPdy, dPdx) + float3(0.0, 0.0, -1e-6));

        float contactWorldR = max(0.35, u.aoRadius * 0.95);
        float broadWorldR   = max(1.10, u.aoRadius * 2.85);
        const float tanHalfFovY = 0.42;
        float projScale = 1.0 / (max(posC.z, 0.45) * tanHalfFovY * 2.0);

        float contactUVR = clamp(contactWorldR * projScale, texel.y * 2.0, 0.08);
        float broadUVR   = clamp(broadWorldR * projScale,   texel.y * 5.0, 0.16);

        float contactAO = 0.0;
        float broadAO   = 0.0;
        float bias = 0.035 + posC.z * 0.0006;

        for (int i = 0; i < 24; i++) {
            float fi = float(i);
            float t = (fi + 0.5) / 24.0;
            float r = sqrt(t);
            float th = fi * 2.3999632 + angle0;
            float2 dir = float2(cos(th), sin(th));

            bool isContact = (i < 12);
            float rad = isContact ? (contactUVR * (r * 1.414)) : (broadUVR * r);
            float maxRange = isContact ? contactWorldR : broadWorldR;

            float2 sUV = clamp(uv + dir * float2(1.0 / aspect, 1.0) * rad, float2(0.002), float2(0.998));
            float sDepth = depthTex.sample(ds, sUV);
            if (sDepth >= 0.9996) continue;

            float3 sPos = getViewPos(sUV, sDepth, aspect);
            float3 v = sPos - posC;
            float dist = length(v);
            if (dist > 0.001 && dist < maxRange) {
                float3 vDir = v / dist;
                float nDotV = dot(normal, vDir) - bias;
                if (nDotV > 0.0) {
                    float falloff = 1.0 - (dist / maxRange);
                    falloff *= falloff;
                    float occ = saturate(nDotV * 1.65) * falloff;
                    if (isContact) contactAO += occ;
                    else           broadAO   += occ;
                }
            }
        }

        contactAO /= 12.0;
        broadAO   /= 12.0;

        float rawAO = contactAO * 0.85 + broadAO * 0.75;
        float distFade = 1.0 - smoothstep(95.0, 165.0, posC.z);
        float shapedAO = pow(saturate(rawAO), 0.82) * u.aoIntensity * 2.35 * distFade;

        half normDepth = half(saturate(posC.z / 80.0));
        return half4(half(clamp(shapedAO, 0.0, 0.86)), normDepth, isHUD, 1.0h);
    }

    // Fallback 2D ENB-style jika device memakai Memoryless Depth
    float scale = max(u.resY, 1.0) / 1080.0;
    float tightRadius = max(3.5, u.aoRadius * 8.5 * scale);
    float wideRadius  = max(12.0, u.aoRadius * 34.0 * scale);
    half normFactor = 1.0h / max(centerLuma + 0.11h, 0.16h);
    half contactAO = 0.0h;
    half broadAO   = 0.0h;
    half brightNeighbors = 0.0h;

    for (int i = 0; i < 24; i++) {
        float fi = float(i);
        float r = sqrt((fi + 0.5) / 24.0);
        float th = fi * 2.3999632 + angle0;
        float rad = (i < 12) ? (tightRadius * (r * 1.414)) : (wideRadius * r);
        float2 sUV = clamp(uv + float2(cos(th), sin(th)) * texel * rad, float2(0.002), float2(0.998));
        half sLuma = getLuma(colorTex.sample(s, sUV).rgb);
        half diff = (sLuma - centerLuma) * normFactor;
        if (diff > 0.015h) {
            if (i < 12) {
                contactAO += smoothstep(0.015h, 0.42h, diff) * half(1.0 - 0.35 * r);
            } else {
                broadAO += smoothstep(0.020h, 0.55h, diff) * (1.0h - smoothstep(0.85h, 1.65h, diff)) * half(1.0 - 0.45 * r);
            }
        }
        brightNeighbors += smoothstep(0.58h, 0.85h, sLuma);
    }

    half raw2D = (contactAO / 12.0h) * 0.72h + (broadAO / 12.0h) * 0.68h;
    half shaped2D = pow(saturate(raw2D), 0.86h) * half(u.aoIntensity * 1.55);
    half avgBright = brightNeighbors / 24.0h;
    half skySuppress = 1.0h - (smoothstep(0.55h, 0.85h, avgBright) * (1.0h - smoothstep(0.08h, 0.42h, half(uv.y))));
    half occ2D = clamp(shaped2D * skySuppress, 0.0h, 0.84h);
    return half4(occ2D, centerLuma, isHUD, 1.0h);
}

fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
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
        centerIsHUD = isThinHUDStroke(colorTex, s, uv, texel, baseLuma);
    }

    if (centerIsHUD) return base;

    half3 col = base.rgb;
    float noise = ignNoise(in.position.xy);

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

    if (useAO) {
        constexpr float2 o8[8] = {
            float2( 2.2,  0.0), float2(-2.2,  0.0), float2( 0.0,  2.2), float2( 0.0, -2.2),
            float2( 1.8,  1.8), float2(-1.8,  1.8), float2( 1.8, -1.8), float2(-1.8, -1.8)
        };
        half depthSensitivity = (u.hasDepth > 0.5) ? 48.0h : 15.0h;
        half ao = aoC.r * 1.5h;
        half wsum = 1.5h;
        for (int i = 0; i < 8; i++) {
            half4 a = aoTex.sample(s, clamp(uv + o8[i] * texel, float2(0.002), float2(0.998)));
            half spatialW = (i < 4) ? 1.0h : 0.75h;
            half w = (a.b > 0.35h) ? 0.0h : (exp(-abs(a.g - aoC.g) * depthSensitivity) * spatialW);
            ao += a.r * w;
            wsum += w;
        }
        half finalAO = saturate(ao / wsum);
        half aoDarken = pow(max(1.0h - finalAO, 0.08h), 1.25h);
        half3 shadowRich = pow(max(col, half3(0.0001h)), half3(1.0h + finalAO * 0.34h));
        col = mix(col, shadowRich, saturate(finalAO * 1.12h)) * aoDarken;
    }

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
                acc += c * smoothstep(0.76h, 0.98h, l) * rw;
                wsum += rw;
                lumaSum += l;
            }
        }
        half avgL = lumaSum / 12.0h;
        half skySuppress = 1.0h - smoothstep(0.42h, 0.68h, avgL);
        half baseGuard   = 1.0h - smoothstep(0.55h, 0.82h, baseLuma);
        half3 bloomAdd   = (acc / wsum) * half(u.bloomIntensity * 2.4) * skySuppress * baseGuard;
        col += bloomAdd * (1.0h - col);
    }

    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.04h), half(saturate(u.tonemap)));
    }

    if (u.gradingIntensity > 0.01) {
        half g = half(u.gradingIntensity);
        half3 graded = (col - 0.5h) * (1.0h + 0.16h * g) + 0.5h;
        half l = getLuma(col);
        half3 tint = mix(half3(0.96h, 1.0h, 1.04h), half3(1.04h, 1.0h, 0.95h), smoothstep(0.25h, 0.75h, l));
        graded *= mix(half3(1.0h), tint, saturate(0.45h * g));
        col = mix(col, saturate(graded), saturate(g * 0.75h));
    }

    col = mix(half3(getLuma(col)), col, half(u.saturation));

    if (u.vignette > 0.01) {
        half d = half(length((uv - 0.5) * 1.4142));
        half v = smoothstep(0.38h, 1.0h, d);
        col *= 1.0h - half(u.vignette) * v * v * 0.65h;
    }

    col += half((noise - 0.5) / 255.0);

    return half4(saturate(col), base.a);
}
)METAL";

// ============================================================================
// Pipeline & Resource Setup
// ============================================================================
static bool IsSupportedDepthFormat(MTLPixelFormat fmt) {
    return (fmt == MTLPixelFormatDepth32Float ||
            fmt == MTLPixelFormatDepth16Unorm ||
            fmt == MTLPixelFormatDepth32Float_Stencil8);
}

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            snprintf(g_statusStr, sizeof(g_statusStr), "Shader gagal compile");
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

    if (!g_mtlDummyDepthTex) {
        MTLTextureDescriptor *dtd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:4 height:4 mipmapped:NO];
        dtd.usage = MTLTextureUsageShaderRead;
        dtd.storageMode = MTLStorageModePrivate;
        g_mtlDummyDepthTex = [device newTextureWithDescriptor:dtd];
    }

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

    return (g_aoPipeline && g_compPipeline && g_mtlCopyTex && g_mtlAOTex && g_mtlDummyDepthTex);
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

    id<MTLTexture> depthForShader = nil;
    os_unfair_lock_lock(&g_depthLock);
    if (g_hasValidDepth && g_mtlDepthViewTex != nil) {
        depthForShader = g_mtlDepthViewTex;
    }
    os_unfair_lock_unlock(&g_depthLock);

    bool runAOPass = (g_aoIntensity > 0.01f);
    bool useDepth  = (runAOPass && depthForShader != nil);

    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    if (!blit) return;
    [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];

    ShaderUniforms u = {
        g_aoIntensity, g_aoRadius, g_bloomIntensity, g_gradingIntensity,
        (float)w, (float)h, g_saturation, g_vignette,
        g_sharpness, g_tonemap, g_motionBlur, g_velX,
        g_velY, g_speedFactor, useDepth ? 1.0f : 0.0f, 0.0f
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
        [aoEnc setFragmentTexture:(useDepth ? depthForShader : g_mtlDummyDepthTex) atIndex:1];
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
    if (!runAOPass) {
        snprintf(g_statusStr, sizeof(g_statusStr), "Ringan (1-Pass)");
    } else if (useDepth) {
        snprintf(g_statusStr, sizeof(g_statusStr), "3D MXAO (Depth %dx%d)", g_depthW, g_depthH);
    } else if (g_memorylessSkipped) {
        snprintf(g_statusStr, sizeof(g_statusStr), "2D ENB-AO (Memoryless Depth)");
    } else {
        snprintf(g_statusStr, sizeof(g_statusStr), "2D ENB-AO (Menunggu Depth)");
    }
}

// ============================================================================
// C Exports & Safe Metal Hooks
// ============================================================================
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)    {
        g_shaderEnabled = enabled;
        if (!enabled) {
            os_unfair_lock_lock(&g_depthLock);
            g_hasValidDepth = false;
            g_activeCmdBufPtr = 0;
            g_activeDepthEncoderPtr = 0;
            g_activeDepthTex = nil;
            os_unfair_lock_unlock(&g_depthLock);
        }
    }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val)     { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val)        { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float val)    { g_bloomIntensity = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val)  { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) void SetSaturation(float val)        { g_saturation = val; }
    __attribute__((visibility("default"))) void SetVignette(float val)          { g_vignette = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val)         { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetTonemap(float val)           { g_tonemap = val; }
    __attribute__((visibility("default"))) void SetMotionBlur(float val)        { g_motionBlur = val; }
    __attribute__((visibility("default"))) void SetMotionVelocity(float vx, float vy, float speed) {
        g_velX = vx;
        g_velY = vy;
        g_speedFactor = speed;
    }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Draw:%d | %dx%d | %s",
                 g_drawnFrames, g_lastW, g_lastH, g_statusStr);
        return g_debugBuffer;
    }
}

static IMP orig_renderCommandEncoderWithDescriptor = NULL;
static IMP orig_endEncoding = NULL;
static IMP orig_presentDrawable = NULL;
static IMP orig_presentDrawableAtTime = NULL;
static IMP orig_presentDrawableAfterMin = NULL;

static void hooked_endEncoding(id self, SEL _cmd) {
    if (orig_endEncoding) {
        ((void (*)(id, SEL))orig_endEncoding)(self, _cmd);
    }

    id<MTLCommandBuffer> cmdBuf = nil;
    id<MTLTexture> dTex = nil;

    os_unfair_lock_lock(&g_depthLock);
    if ((uintptr_t)self == g_activeDepthEncoderPtr && g_activeCmdBufPtr != 0 && g_activeDepthTex != nil) {
        cmdBuf = (__bridge id<MTLCommandBuffer>)(void *)g_activeCmdBufPtr;
        dTex   = g_activeDepthTex;
        g_activeDepthEncoderPtr = 0;
        g_activeCmdBufPtr       = 0;
        g_activeDepthTex        = nil;
    }
    os_unfair_lock_unlock(&g_depthLock);

    if (!cmdBuf || !dTex || dTex.storageMode == MTLStorageModeMemoryless) return;

    NSUInteger dw = dTex.width;
    NSUInteger dh = dTex.height;
    MTLPixelFormat dfmt = dTex.pixelFormat;
    if (!IsSupportedDepthFormat(dfmt) || dw < 320 || dh < 240) return;

    Class tdCls = objc_getClass("MTLTextureDescriptor");
    if (!tdCls || !cmdBuf.device) return;

    os_unfair_lock_lock(&g_depthLock);
    if (!g_mtlDepthCopyTex || g_mtlDepthCopyTex.width != dw || g_mtlDepthCopyTex.height != dh || g_mtlDepthFormat != dfmt) {
        MTLTextureDescriptor *dtd = [tdCls texture2DDescriptorWithPixelFormat:dfmt width:dw height:dh mipmapped:NO];
        dtd.usage = MTLTextureUsageShaderRead;
        dtd.storageMode = MTLStorageModePrivate;
        g_mtlDepthCopyTex = [cmdBuf.device newTextureWithDescriptor:dtd];
        g_mtlDepthFormat  = dfmt;

        if (g_mtlDepthCopyTex) {
            if (dfmt == MTLPixelFormatDepth32Float_Stencil8) {
                g_mtlDepthViewTex = [g_mtlDepthCopyTex newTextureViewWithPixelFormat:MTLPixelFormatDepth32Float];
            } else {
                g_mtlDepthViewTex = g_mtlDepthCopyTex;
            }
        } else {
            g_mtlDepthViewTex = nil;
        }
    }

    if (g_mtlDepthCopyTex && g_mtlDepthViewTex) {
        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        if (blit) {
            [blit copyFromTexture:dTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(dw, dh, 1) toTexture:g_mtlDepthCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [blit endEncoding];
            g_depthW = (int)dw;
            g_depthH = (int)dh;
            g_hasValidDepth = true;
        }
    }
    os_unfair_lock_unlock(&g_depthLock);
}

static id hooked_renderCommandEncoderWithDescriptor(id self, SEL _cmd, MTLRenderPassDescriptor *descriptor) {
    bool captureDepth = false;
    id<MTLTexture> dTex = nil;

    if (g_shaderEnabled && g_aoIntensity > 0.01f && descriptor && descriptor.depthAttachment) {
        dTex = descriptor.depthAttachment.texture;
        id<MTLTexture> cTex = descriptor.colorAttachments[0].texture;
        if (dTex && cTex && dTex.textureType == MTLTextureType2D && dTex.sampleCount == 1 && IsSupportedDepthFormat(dTex.pixelFormat)) {
            if (dTex.storageMode == MTLStorageModeMemoryless) {
                g_memorylessSkipped = true;
            } else {
                NSUInteger minW = (g_lastW > 0) ? (NSUInteger)(g_lastW / 2) : 320;
                NSUInteger minH = (g_lastH > 0) ? (NSUInteger)(g_lastH / 2) : 240;
                if (dTex.width >= minW && dTex.height >= minH) {
                    if (descriptor.depthAttachment.storeAction == MTLStoreActionDontCare) {
                        descriptor.depthAttachment.storeAction = MTLStoreActionStore;
                    }
                    captureDepth = true;
                }
            }
        }
    }

    id encoder = nil;
    if (orig_renderCommandEncoderWithDescriptor) {
        encoder = ((id (*)(id, SEL, MTLRenderPassDescriptor *))orig_renderCommandEncoderWithDescriptor)(self, _cmd, descriptor);
    }

    if (captureDepth && encoder) {
        os_unfair_lock_lock(&g_depthLock);
        if (!orig_endEncoding) {
            Class encCls = [encoder class];
            if (encCls) {
                Method mEnd = class_getInstanceMethod(encCls, @selector(endEncoding));
                if (mEnd) {
                    orig_endEncoding = method_getImplementation(mEnd);
                    method_setImplementation(mEnd, (IMP)hooked_endEncoding);
                }
            }
        }
        g_activeCmdBufPtr       = (uintptr_t)self;
        g_activeDepthEncoderPtr = (uintptr_t)encoder;
        g_activeDepthTex        = dTex;
        os_unfair_lock_unlock(&g_depthLock);
    }

    return encoder;
}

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
                Method mEnc = class_getInstanceMethod(cbCls, @selector(renderCommandEncoderWithDescriptor:));
                if (mEnc) { orig_renderCommandEncoderWithDescriptor = method_getImplementation(mEnc); method_setImplementation(mEnc, (IMP)hooked_renderCommandEncoderWithDescriptor); }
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
