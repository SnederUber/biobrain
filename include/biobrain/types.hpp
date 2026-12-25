#pragma once

#include <cstdint>

namespace bio {

constexpr int kComps = 4;
constexpr int kRegionCount = 7;
constexpr int kChemCount = 6;
constexpr int kActionCount = 8;
constexpr int kMaxSynapseBytes = 40;

enum Comp : int {
    SOMA = 0,
    AIS = 1,
    BASAL = 2,
    APICAL = 3
};

enum class Region : uint8_t {
    Neocortex = 0,
    Thalamus = 1,
    Hippocampus = 2,
    BasalGanglia = 3,
    Cerebellum = 4,
    AmygdalaHypothalamus = 5,
    Brainstem = 6
};

enum class Chemical : uint8_t {
    Dopamine = 0,
    Acetylcholine = 1,
    Norepinephrine = 2,
    Serotonin = 3,
    Cortisol = 4,
    Adenosine = 5
};

enum class Action : uint8_t {
    Forward = 0,
    Backward = 1,
    TurnLeft = 2,
    TurnRight = 3,
    GazeLeft = 4,
    GazeRight = 5,
    Push = 6,
    Vocalize = 7
};

enum class CellClass : uint8_t {
    Pyramidal = 0,
    Interneuron = 1,
    ThalamicRelay = 2,
    HippPyramidal = 3,
    HippGranule = 4,
    Purkinje = 5,
    CerebellarGranule = 6,
    Msn = 7,
    Neuromodulatory = 8,
    Motor = 9,
    SensoryRelay = 10,
    Generic = 11
};

enum class SynKind : uint8_t {
    Ampa = 0,
    Nmda = 1,
    GabaA = 2,
    GabaB = 3
};

enum class GroupId : uint8_t {
    None = 0,
    RelayVisOn,
    RelayVisOff,
    RelayVisRg,
    RelayVisBy,
    RelayAudio,
    RelayAudioSpace,
    RelayOlfL,
    RelayOlfR,
    RelayTact,
    RelayProp,
    V1Feature,
    A1Feature,
    SomatoFeature,
    AssocCortex,
    Pfc,
    PredTop,
    PredErr,
    MotorChannel0,
    MotorChannelLast = MotorChannel0 + kActionCount - 1,
    DgCore = 32,
    Ca3Core,
    Ca1Core,
    SubiculumCore,
    StriatumGo0,
    StriatumGoLast = StriatumGo0 + kActionCount - 1,
    StriatumNoGo0,
    StriatumNoGoLast = StriatumNoGo0 + kActionCount - 1,
    Gpi0,
    Gpe0 = Gpi0 + kActionCount,
    Stn = Gpe0 + kActionCount,
    CerebGranule,
    PurkinjeCore,
    DeepNuclei,
    InferiorOlive,
    HypEnergy,
    HypPain,
    HypCuriosity,
    HypSleep,
    Hpa,
    AmygdalaPos,
    AmygdalaNeg,
    VtaDa,
    LocusCoeruleus,
    Raphe,
    BasalForebrainAch,
    ArousalWake,
    MotorForward,
    MotorBackward,
    MotorTurnLeft,
    MotorTurnRight,
    MotorGazeLeft,
    MotorGazeRight,
    MotorPush,
    MotorVocalPitch,
    MotorVocalRes,
    MotorVocalAmp,
    ReflexOrientL,
    ReflexOrientR,
    ReflexWithdraw,
    ReflexForageL,
    ReflexForageR,
    CpgExplore,
    CpgBabble,
    NavTargetX,
    NavTargetY,
    NavCurrentX,
    NavCurrentY,
    NavSteer,
    PredExpect,
    Count
};

inline uint8_t u8(GroupId g) { return static_cast<uint8_t>(g); }

inline Region region_from_u8(uint8_t v) {
    return v < kRegionCount ? static_cast<Region>(v) : Region::Neocortex;
}

struct RegionFractions {
    double f[kRegionCount];
};

inline RegionFractions region_fractions() {
    return {{0.55, 0.06, 0.10, 0.08, 0.12, 0.05, 0.04}};
}

}
