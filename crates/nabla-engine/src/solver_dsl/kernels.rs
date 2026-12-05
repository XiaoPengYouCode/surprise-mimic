// Derived from NablaEngine 1.0.5 under Apache-2.0.

use cubecl::prelude::*;

use super::ops::*;

const ADJ_A: i32 = 71;
const ADJ_A2: i32 = 93;
const ADJ_AADV: i32 = 1505;
const ADJ_ABAR: i32 = 1508;
const ADJ_AL: i32 = 760;
const ADJ_AL2: i32 = 853;
const ADJ_AT: i32 = 106;
const ADJ_BA: i32 = 1511;
const ADJ_BA2: i32 = 1513;
const ADJ_BAL: i32 = 1510;
const ADJ_BAL2: i32 = 1512;
const ADJ_BODY_A: i32 = 0;
const ADJ_BODY_Q: i32 = 357;
const ADJ_BODY_V: i32 = 1504;
const ADJ_BVL: i32 = 1515;
const ADJ_BVY: i32 = 1517;
const ADJ_BW: i32 = 1509;
const ADJ_BWL: i32 = 1514;
const ADJ_BWY: i32 = 1516;
const ADJ_CLAMP: i32 = 315;
const ADJ_COM: i32 = 311;
const ADJ_CON: i32 = 323;
const ADJ_DEV_AADV: i32 = 93;
const ADJ_DEV_ABAR: i32 = 665;
const ADJ_DEV_BA: i32 = 186;
const ADJ_DEV_BA2: i32 = 372;
const ADJ_DEV_BAL: i32 = 93;
const ADJ_DEV_BAL2: i32 = 279;
const ADJ_DEV_BVL: i32 = 558;
const ADJ_DEV_BVY: i32 = 744;
const ADJ_DEV_BW: i32 = 0;
const ADJ_DEV_BWL: i32 = 465;
const ADJ_DEV_BWY: i32 = 651;
const ADJ_DEV_FB: i32 = 837;
const ADJ_DEV_L: i32 = 0;
const ADJ_DEV_TB: i32 = 930;
const ADJ_DEV_V: i32 = 0;
const ADJ_DEV_Y: i32 = 630;
const ADJ_FB: i32 = 1518;
const ADJ_FLAGS: i32 = 356;
const ADJ_FRIC: i32 = 314;
const ADJ_GQ: i32 = 102;
const ADJ_GX: i32 = 0;
const ADJ_HDR: i32 = 355;
const ADJ_L: i32 = 1506;
const ADJ_LAM: i32 = 176;
const ADJ_NY: i32 = 141;
const ADJ_PQ: i32 = 247;
const ADJ_PV: i32 = 282;
const ADJ_Q: i32 = 0;
const ADJ_QBAR: i32 = 211;
const ADJ_RB: i32 = 0;
const ADJ_TB: i32 = 1519;
const ADJ_UBAR: i32 = 282;
const ADJ_V: i32 = 36;
const ADJ_VBAR: i32 = 247;
const ADJ_VL: i32 = 186;
const ADJ_VY: i32 = 279;
const ADJ_W: i32 = 667;
const ADJ_WL: i32 = 946;
const ADJ_WY: i32 = 1039;
const ADJ_X: i32 = 481;
const ADJ_Y: i32 = 1507;
const ADJ_Z: i32 = 574;
const ADJ_ZONE: i32 = 317;
const ADJ_ZR: i32 = 238;
const CAP_CAP_A1: i32 = 0;
const CAP_CAP_A2: i32 = 3;
const CAP_CAP_DET: i32 = 14;
const CAP_CAP_DIF: i32 = 6;
const CAP_CAP_MA: i32 = 9;
const CAP_CAP_MB: i32 = 10;
const CAP_CAP_MC: i32 = 11;
const CAP_CAP_U: i32 = 12;
const CAP_CAP_V: i32 = 13;
const HAND_CON_DIM: i32 = 4284;
const HAND_CON_DIST: i32 = 6273;
const HAND_CON_DOF: i32 = 5121;
const HAND_CON_FRAME: i32 = 6529;
const HAND_CON_J: i32 = 1084;
const HAND_CON_MASK: i32 = 6145;
const HAND_CON_MU: i32 = 4156;
const HAND_CON_ND: i32 = 4476;
const HAND_CON_NROW: i32 = 4412;
const HAND_CON_PAIR: i32 = 4220;
const HAND_CON_POS: i32 = 6337;
const HAND_CON_ROW: i32 = 4348;
const HAND_EFC_A: i32 = 4737;
const HAND_EFC_AREF: i32 = 892;
const HAND_EFC_B: i32 = 4929;
const HAND_EFC_D: i32 = 700;
const HAND_EFC_KIND: i32 = 4545;
const HAND_M: i32 = 0;
const HAND_MIN_NU_BITS: i32 = 4544;
const HAND_NCON: i32 = 4540;
const HAND_NEFC: i32 = 4541;
const HAND_NEFC_DOF: i32 = 4542;
const HAND_QACC0: i32 = 665;
const HAND_QSM: i32 = 630;
const HAND_UNSUPPORTED: i32 = 4543;
const POST_CBUF: i32 = 0;
const POST_CON_C: i32 = 0;
const POST_CON_DIM: i32 = 2810;
const POST_CON_DOF: i32 = 3010;
const POST_CON_DOT: i32 = 0;
const POST_CON_J: i32 = 3009;
const POST_CON_MASK: i32 = 3011;
const POST_CON_MU: i32 = 3006;
const POST_CON_ND: i32 = 2938;
const POST_CON_NROW: i32 = 2874;
const POST_CON_PAIR: i32 = 3008;
const POST_CON_ROW: i32 = 2746;
const POST_EFC_A: i32 = 1976;
const POST_EFC_AREF: i32 = 3007;
const POST_EFC_B: i32 = 2168;
const POST_EFC_D: i32 = 1400;
const POST_EFC_JAR: i32 = 1592;
const POST_EFC_JV: i32 = 192;
const POST_EFC_KIND: i32 = 1784;
const POST_GRAD: i32 = 0;
const POST_L: i32 = 630;
const POST_M: i32 = 0;
const POST_MA: i32 = 1295;
const POST_MP: i32 = 0;
const POST_NEFC: i32 = 2360;
const POST_NEFC_DOF: i32 = 2361;
const POST_P: i32 = 0;
const POST_QACC: i32 = 1260;
const POST_QACC0: i32 = 3005;
const POST_QPOS: i32 = 3002;
const POST_QSM: i32 = 3004;
const POST_QVEL: i32 = 3003;
const POST_TMP: i32 = 0;
const PRE_A: i32 = 93;
const PRE_AL: i32 = 0;
const PRE_CAND: i32 = 430;
const PRE_COM: i32 = 1512;
const PRE_CON_DIM: i32 = 1582;
const PRE_CON_DIST: i32 = 1966;
const PRE_CON_DOF: i32 = 1970;
const PRE_CON_DOT: i32 = 238;
const PRE_CON_FRAME: i32 = 1968;
const PRE_CON_J: i32 = 1969;
const PRE_CON_MASK: i32 = 1971;
const PRE_CON_MU: i32 = 1838;
const PRE_CON_ND: i32 = 1774;
const PRE_CON_NROW: i32 = 1710;
const PRE_CON_PAIR: i32 = 1518;
const PRE_CON_POS: i32 = 1967;
const PRE_CON_ROW: i32 = 1646;
const PRE_CON_SLOT: i32 = 1902;
const PRE_EFC_A: i32 = 1973;
const PRE_EFC_AREF: i32 = 1976;
const PRE_EFC_B: i32 = 1974;
const PRE_EFC_D: i32 = 1975;
const PRE_EFC_KIND: i32 = 1972;
const PRE_F: i32 = 186;
const PRE_FRIC: i32 = 1515;
const PRE_GQ: i32 = 102;
const PRE_GX: i32 = 0;
const PRE_J: i32 = 372;
const PRE_L: i32 = 0;
const PRE_M: i32 = 1335;
const PRE_N: i32 = 279;
const PRE_NEFC: i32 = 1516;
const PRE_NEFC_DOF: i32 = 1517;
const PRE_Q: i32 = 0;
const PRE_QACC0: i32 = 1477;
const PRE_QPOS: i32 = 1336;
const PRE_QSM: i32 = 1442;
const PRE_QVEL: i32 = 1372;
const PRE_V: i32 = 310;
const PRE_W: i32 = 217;
const PRE_X: i32 = 124;
const PRE_ZERO: i32 = 1407;
const TABLE_ANC: i32 = 968;
const TABLE_ANCMASK: i32 = 2666;
const TABLE_ARMATURE: i32 = 902;
const TABLE_AXIS: i32 = 465;
const TABLE_BINVW: i32 = 2407;
const TABLE_CHILD: i32 = 155;
const TABLE_DADR: i32 = 93;
const TABLE_DEPTH: i32 = 31;
const TABLE_DINVW: i32 = 2438;
const TABLE_DOFBODY: i32 = 2631;
const TABLE_DSOLIMP: i32 = 2622;
const TABLE_DSOLREF: i32 = 2620;
const TABLE_FLOSS: i32 = 2473;
const TABLE_FRCLIM: i32 = 1410;
const TABLE_GBODY: i32 = 1965;
const TABLE_GPOS: i32 = 2135;
const TABLE_GQUAT: i32 = 2237;
const TABLE_GRAV: i32 = 899;
const TABLE_GRBOUND: i32 = 2373;
const TABLE_GSIZE: i32 = 2033;
const TABLE_GTYPE: i32 = 1999;
const TABLE_HCOL: i32 = 2697;
const TABLE_INERT: i32 = 806;
const TABLE_IPOS: i32 = 558;
const TABLE_IQUAT: i32 = 651;
const TABLE_JLIM: i32 = 2578;
const TABLE_JRANGE: i32 = 2508;
const TABLE_JSOLIMP: i32 = 2615;
const TABLE_JSOLREF: i32 = 2613;
const TABLE_KP: i32 = 1340;
const TABLE_KV: i32 = 1375;
const TABLE_MASS: i32 = 775;
const TABLE_MISC: i32 = 1445;
const TABLE_NANC: i32 = 937;
const TABLE_NCHILD: i32 = 124;
const TABLE_PARENT: i32 = 0;
const TABLE_POS: i32 = 248;
const TABLE_PSET: i32 = 1949;
const TABLE_PWORD: i32 = 1447;
const TABLE_QADR: i32 = 62;
const TABLE_QUAT: i32 = 341;
const TABLE_SOPT: i32 = 2627;

#[cube(launch)]
pub fn k_pre(
    gpu_qpos: &[u32],
    gpu_qvel: &[u32],
    gpu_ctrl: &[u32],
    gpu_fric: &[u32],
    gpu_com: &[u32],
    gpu_work: &mut [u32],
    gpu_ocon: &mut [u32],
    gpu_tape_buf: &mut [u32],
    nw: i32,
    k: i32,
    nsub: i32,
    has_tape: i32,
    model: &[u32],
) {
    let mut private_mem = Array::<u32>::new(2usize);
    let private = private_mem.as_mut_slice();
    let mut shared_mem = Shared::<[u32]>::new_slice(1977usize);
    let shared = shared_mem.as_mut_slice();
    let atomics_mem = Shared::<[Atomic<i32>]>::new_slice(3usize);
    let atomics = &atomics_mem;
    let mut nw = nw;
    let mut k = k;
    let mut nsub = nsub;
    let mut tape = (if (has_tape != 0i32) { 0i32 } else { NULL });
    private[0i32 as usize] = UNIT_POS_X;
    private[1i32 as usize] = ((CUBE_POS_X * (1i32 as u32)) + (UNIT_POS_X / (32i32 as u32)));
    let mut lane = ((private[0i32 as usize] & (31i32 as u32)) as i32);
    let mut w = (private[1i32 as usize] as i32);
    if (w >= nw) {
        terminate!();
    }
    {
        let temp_1 = (((UNIT_POS_X / (32i32 as u32)) as i32) * 1977i32);
        let temp_2 = (w * 7105i32);
        pre_world_0(
            temp_1,
            temp_2,
            w,
            lane,
            0i32,
            0i32,
            0i32,
            0i32,
            0i32,
            k,
            nsub,
            0i32,
            tape,
            atomics,
            gpu_work,
            model,
            shared,
            gpu_qpos,
            gpu_qvel,
            gpu_ctrl,
            gpu_fric,
            gpu_com,
            gpu_ocon,
            gpu_tape_buf,
        )
    };
}

#[cube]
fn pre_world_0(
    s: i32,
    g: i32,
    w: i32,
    lane: i32,
    qpos: i32,
    qvel: i32,
    ctrl: i32,
    fric: i32,
    com: i32,
    k: i32,
    nsub: i32,
    ocon: i32,
    tape: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &[u32],
    storage_2: &[u32],
    storage_3: &[u32],
    storage_4: &[u32],
    storage_5: &[u32],
    storage_6: &mut [u32],
    storage_7: &mut [u32],
) {
    {
        let mut i = lane;
        while (i < 36i32) {
            storage_0[((s + PRE_QPOS) + i) as usize] = u32::reinterpret(f32::reinterpret(
                storage_1[(qpos + ((w * 36i32) + i)) as usize],
            ));
            i = (i + 32i32);
        }
    }
    {
        let mut i = lane;
        while (i < 35i32) {
            storage_0[((s + PRE_QVEL) + i) as usize] = u32::reinterpret(f32::reinterpret(
                storage_2[(qvel + ((w * 35i32) + i)) as usize],
            ));
            i = (i + 32i32);
        }
    }
    if (lane < 3i32) {
        storage_0[((s + PRE_COM) + lane) as usize] = u32::reinterpret(f32::reinterpret(
            storage_5[(com + ((w * 3i32) + lane)) as usize],
        ));
    }
    if (lane == 0i32) {
        storage_0[(s + PRE_FRIC) as usize] =
            u32::reinterpret(f32::reinterpret(storage_4[(fric + w) as usize]));
        atomics[1i32 as usize].store(
            (if (k != 0i32) {
                (gpu_work[(g + HAND_UNSUPPORTED) as usize] as i32)
            } else {
                0i32
            }),
        );
        storage_0[(s + PRE_M) as usize] = (g + HAND_M) as u32;
        storage_0[(s + PRE_CON_DIST) as usize] = (g + HAND_CON_DIST) as u32;
        storage_0[(s + PRE_CON_POS) as usize] = (g + HAND_CON_POS) as u32;
        storage_0[(s + PRE_CON_FRAME) as usize] = (g + HAND_CON_FRAME) as u32;
        storage_0[(s + PRE_CON_J) as usize] = (g + HAND_CON_J) as u32;
        storage_0[(s + PRE_CON_DOF) as usize] = (g + HAND_CON_DOF) as u32;
        storage_0[(s + PRE_CON_MASK) as usize] = (g + HAND_CON_MASK) as u32;
        storage_0[(s + PRE_EFC_KIND) as usize] = (g + HAND_EFC_KIND) as u32;
        storage_0[(s + PRE_EFC_A) as usize] = (g + HAND_EFC_A) as u32;
        storage_0[(s + PRE_EFC_B) as usize] = (g + HAND_EFC_B) as u32;
        storage_0[(s + PRE_EFC_D) as usize] = (g + HAND_EFC_D) as u32;
        storage_0[(s + PRE_EFC_AREF) as usize] = (g + HAND_EFC_AREF) as u32;
    }
    sync_cube();
    {
        let temp_1 = (ctrl + (w * (35i32 - 6i32)));
        let temp_2 = (if (tape != NULL) {
            (tape + (((w * nsub) + k) * 1472i32))
        } else {
            NULL
        });
        substep_pre_0(
            s, temp_1, lane, temp_2, atomics, gpu_work, model, storage_0, storage_3, storage_7,
        )
    };
    let mut ncon = min(atomics[0i32 as usize].load(), 64i32);
    {
        let mut i = lane;
        while (i < 35i32) {
            gpu_work[((g + HAND_QSM) + i) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[((s + PRE_QSM) + i) as usize]));
            gpu_work[((g + HAND_QACC0) + i) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[((s + PRE_QACC0) + i) as usize]));
            i = (i + 32i32);
        }
    }
    {
        let mut c = lane;
        while (c < ncon) {
            gpu_work[((g + HAND_CON_PAIR) + c) as usize] =
                (storage_0[((s + PRE_CON_PAIR) + c) as usize] as i32) as u32;
            gpu_work[((g + HAND_CON_DIM) + c) as usize] =
                (storage_0[((s + PRE_CON_DIM) + c) as usize] as i32) as u32;
            gpu_work[((g + HAND_CON_ROW) + c) as usize] =
                (storage_0[((s + PRE_CON_ROW) + c) as usize] as i32) as u32;
            gpu_work[((g + HAND_CON_NROW) + c) as usize] =
                (storage_0[((s + PRE_CON_NROW) + c) as usize] as i32) as u32;
            gpu_work[((g + HAND_CON_ND) + c) as usize] =
                (storage_0[((s + PRE_CON_ND) + c) as usize] as i32) as u32;
            gpu_work[((g + HAND_CON_MU) + c) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[((s + PRE_CON_MU) + c) as usize]));
            c = (c + 32i32);
        }
    }
    if (lane == 0i32) {
        gpu_work[(g + HAND_NCON) as usize] = (atomics[0i32 as usize].load()) as u32;
        gpu_work[(g + HAND_NEFC) as usize] = (storage_0[(s + PRE_NEFC) as usize] as i32) as u32;
        gpu_work[(g + HAND_NEFC_DOF) as usize] =
            (storage_0[(s + PRE_NEFC_DOF) as usize] as i32) as u32;
        gpu_work[(g + HAND_UNSUPPORTED) as usize] = (atomics[1i32 as usize].load()) as u32;
        gpu_work[(g + HAND_MIN_NU_BITS) as usize] = (atomics[2i32 as usize].load()) as u32;
    }
    if (k == (nsub - 1i32)) {
        {
            let mut c = lane;
            while (c < 64i32) {
                let mut o = (ocon + (((w * 64i32) + c) * 8i32));
                let mut v = (c < ncon);
                storage_6[o as usize] = u32::reinterpret(
                    (if v {
                        ((storage_0[((s + PRE_CON_PAIR) + c) as usize] as i32) as f32)
                    } else {
                        (-1f32)
                    }),
                );
                storage_6[(o + 1i32) as usize] = u32::reinterpret(
                    (if v {
                        f32::reinterpret(
                            gpu_work
                                [((storage_0[(s + PRE_CON_DIST) as usize] as i32) + c) as usize],
                        )
                    } else {
                        0f32
                    }),
                );
                {
                    let mut t = 0i32;
                    while (t < 3i32) {
                        storage_6[(o + (2i32 + t)) as usize] = u32::reinterpret(
                            (if v {
                                f32::reinterpret(
                                    gpu_work[(((storage_0[(s + PRE_CON_POS) as usize] as i32)
                                        + (c * 3i32))
                                        + t) as usize],
                                )
                            } else {
                                0f32
                            }),
                        );
                        storage_6[(o + (5i32 + t)) as usize] = u32::reinterpret(
                            (if v {
                                f32::reinterpret(
                                    gpu_work[(((storage_0[(s + PRE_CON_FRAME) as usize] as i32)
                                        + (c * 9i32))
                                        + t) as usize],
                                )
                            } else {
                                0f32
                            }),
                        );
                        t = t + 1i32;
                    }
                }
                c = (c + 32i32);
            }
        }
    }
    sync_cube();
}

#[cube]
fn substep_pre_0(
    s: i32,
    ctrl: i32,
    lane: i32,
    rec: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &[u32],
    storage_2: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(288usize);
    let private = private_mem.as_mut_slice();
    let mut h = f32::reinterpret(model[TABLE_MISC as usize]);
    let mut b = lane;
    let mut d = (if (b < 31i32) {
        (model[(TABLE_DEPTH + b) as usize] as i32)
    } else {
        (-1i32)
    });
    let mut p = (if (b < 31i32) {
        (model[(TABLE_PARENT + b) as usize] as i32)
    } else {
        0i32
    });
    if (rec != NULL) {
        {
            let temp_1 = (rec + 44i32);
            let temp_2 = (s + PRE_QPOS);
            tape_put_0(temp_1, temp_2, 36i32, 36i32, lane, storage_2, storage_0)
        };
        {
            let temp_3 = (rec + 80i32);
            let temp_4 = (s + PRE_QVEL);
            tape_put_0(temp_3, temp_4, 35i32, 35i32, lane, storage_2, storage_0)
        };
    }
    if (lane == 0i32) {
        storage_0[(s + PRE_Q) as usize] = u32::reinterpret(1f32);
        storage_0[((s + PRE_Q) + 1i32) as usize] = u32::reinterpret({
            let temp_6 = {
                let temp_5 = 0f32;
                storage_0[((s + PRE_Q) + 3i32) as usize] = u32::reinterpret(temp_5);
                temp_5
            };
            storage_0[((s + PRE_Q) + 2i32) as usize] = u32::reinterpret(temp_6);
            temp_6
        });
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_0[((s + PRE_X) + k) as usize] = u32::reinterpret({
                    let temp_10 = {
                        let temp_9 = {
                            let temp_8 = {
                                let temp_7 = 0f32;
                                storage_0[(((s + 403i32) + PRE_A) + k) as usize] =
                                    u32::reinterpret(temp_7);
                                temp_7
                            };
                            storage_0[(((s + 403i32) + PRE_AL) + k) as usize] =
                                u32::reinterpret(temp_8);
                            temp_8
                        };
                        storage_0[((s + PRE_V) + k) as usize] = u32::reinterpret(temp_9);
                        temp_9
                    };
                    storage_0[((s + PRE_W) + k) as usize] = u32::reinterpret(temp_10);
                    temp_10
                });
                k = k + 1i32;
            }
        }
        atomics[0i32 as usize].store(0i32);
        storage_0[(s + PRE_NEFC) as usize] = (0i32) as u32;
        atomics[2i32 as usize].store(2139095040i32);
    }
    {
        let mut i = lane;
        while (i < 35i32) {
            storage_0[((s + PRE_ZERO) + i) as usize] = u32::reinterpret(0f32);
            i = (i + 32i32);
        }
    }
    {
        let mut i = lane;
        while (i < ((35i32 * (35i32 + 1i32)) / 2i32)) {
            gpu_work[((storage_0[(s + PRE_M) as usize] as i32) + i) as usize] =
                u32::reinterpret(0f32);
            i = (i + 32i32);
        }
    }
    sync_cube();
    {
        let mut L = 1i32;
        while (L <= 11i32) {
            if (d == L) {
                {
                    let mut k = 0i32;
                    while (k < 4i32) {
                        private[k as usize] = u32::reinterpret(f32::reinterpret(
                            storage_0[(((s + PRE_Q) + (p * 4i32)) + k) as usize],
                        ));
                        k = k + 1i32;
                    }
                }
                {
                    let mut k = 0i32;
                    while (k < 3i32) {
                        private[(4i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            storage_0[(((s + PRE_X) + (p * 3i32)) + k) as usize],
                        ));
                        private[(7i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            storage_0[(((s + PRE_W) + (p * 3i32)) + k) as usize],
                        ));
                        private[(10i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            storage_0[(((s + PRE_V) + (p * 3i32)) + k) as usize],
                        ));
                        private[(13i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            storage_0[((((s + 403i32) + PRE_AL) + (p * 3i32)) + k) as usize],
                        ));
                        private[(16i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            storage_0[((((s + 403i32) + PRE_A) + (p * 3i32)) + k) as usize],
                        ));
                        k = k + 1i32;
                    }
                }
                {
                    let temp_11 = (s + PRE_QPOS);
                    let temp_12 = (s + PRE_QVEL);
                    let temp_13 = (s + PRE_ZERO);
                    fwd_body_0(
                        b, 0i32, 4i32, 7i32, 10i32, 13i32, 16i32, temp_11, temp_12, temp_13, 19i32,
                        23i32, 26i32, 29i32, 32i32, 35i32, model, private, storage_0,
                    )
                };
                {
                    let mut k = 0i32;
                    while (k < 4i32) {
                        storage_0[(((s + PRE_Q) + (b * 4i32)) + k) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(19i32 + k) as usize]));
                        k = k + 1i32;
                    }
                }
                {
                    let mut k = 0i32;
                    while (k < 3i32) {
                        storage_0[(((s + PRE_X) + (b * 3i32)) + k) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(23i32 + k) as usize]));
                        storage_0[(((s + PRE_W) + (b * 3i32)) + k) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(26i32 + k) as usize]));
                        storage_0[(((s + PRE_V) + (b * 3i32)) + k) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(29i32 + k) as usize]));
                        storage_0[((((s + 403i32) + PRE_AL) + (b * 3i32)) + k) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(32i32 + k) as usize]));
                        storage_0[((((s + 403i32) + PRE_A) + (b * 3i32)) + k) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(35i32 + k) as usize]));
                        k = k + 1i32;
                    }
                }
            }
            sync_cube();
            L = L + 1i32;
        }
    }
    private[38i32 as usize] = u32::reinterpret(f32::reinterpret(
        storage_0[((s + PRE_X) + (1i32 * 3i32)) as usize],
    ));
    private[39i32 as usize] = u32::reinterpret(f32::reinterpret(
        storage_0[(((s + PRE_X) + (1i32 * 3i32)) + 1i32) as usize],
    ));
    private[40i32 as usize] = u32::reinterpret(f32::reinterpret(
        storage_0[(((s + PRE_X) + (1i32 * 3i32)) + 2i32) as usize],
    ));
    if (if (b >= 1i32) { (b < 31i32) } else { false }) {
        {
            let mut k = 0i32;
            while (k < 4i32) {
                private[(44i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[(((s + PRE_Q) + (b * 4i32)) + k) as usize],
                ));
                k = k + 1i32;
            }
        }
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[(48i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[(((s + PRE_X) + (b * 3i32)) + k) as usize],
                ));
                private[(51i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[(((s + PRE_W) + (b * 3i32)) + k) as usize],
                ));
                private[(54i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[((((s + 403i32) + PRE_AL) + (b * 3i32)) + k) as usize],
                ));
                private[(57i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[((((s + 403i32) + PRE_A) + (b * 3i32)) + k) as usize],
                ));
                k = k + 1i32;
            }
        }
        {
            let temp_14 = (s + PRE_COM);
            body_ipos_0(b, temp_14, 41i32, model, storage_0, private)
        };
        body_force_0(
            b, 44i32, 51i32, 54i32, 57i32, 41i32, 60i32, 63i32, model, private,
        );
        body_inertia_0(b, 44i32, 48i32, 38i32, 41i32, 66i32, model, private);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_0[((((s + 403i32) + PRE_F) + (b * 3i32)) + k) as usize] =
                    u32::reinterpret(f32::reinterpret(private[(60i32 + k) as usize]));
                storage_0[((((s + 403i32) + PRE_N) + (b * 3i32)) + k) as usize] =
                    u32::reinterpret(f32::reinterpret(private[(63i32 + k) as usize]));
                k = k + 1i32;
            }
        }
        {
            let mut k = 0i32;
            while (k < 10i32) {
                storage_0[((((s + 403i32) + PRE_J) + (b * 10i32)) + k) as usize] =
                    u32::reinterpret(f32::reinterpret(private[(66i32 + k) as usize]));
                k = k + 1i32;
            }
        }
        if (b >= 2i32) {
            dof_motion_0(b, 0i32, 44i32, 48i32, 38i32, 76i32, 79i32, model, private);
            {
                let mut k = 0i32;
                while (k < 3i32) {
                    storage_0[(((s + PRE_W) + (b * 3i32)) + k) as usize] =
                        u32::reinterpret(f32::reinterpret(private[(76i32 + k) as usize]));
                    storage_0[(((s + PRE_V) + (b * 3i32)) + k) as usize] =
                        u32::reinterpret(f32::reinterpret(private[(79i32 + k) as usize]));
                    k = k + 1i32;
                }
            }
        }
    }
    sync_cube();
    {
        let mut L = (11i32 - 1i32).runtime();
        while (L >= 1i32) {
            if (if (d == L) {
                ((model[(TABLE_NCHILD + b) as usize] as i32) > 0i32)
            } else {
                false
            }) {
                let mut nch = (model[(TABLE_NCHILD + b) as usize] as i32);
                {
                    let mut k = 0i32;
                    while (k < 3i32) {
                        private[(82i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            storage_0[(((s + PRE_X) + (b * 3i32)) + k) as usize],
                        ));
                        private[(85i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            storage_0[((((s + 403i32) + PRE_F) + (b * 3i32)) + k) as usize],
                        ));
                        private[(88i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            storage_0[((((s + 403i32) + PRE_N) + (b * 3i32)) + k) as usize],
                        ));
                        k = k + 1i32;
                    }
                }
                {
                    let mut k = 0i32;
                    while (k < 10i32) {
                        private[(91i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            storage_0[((((s + 403i32) + PRE_J) + (b * 10i32)) + k) as usize],
                        ));
                        k = k + 1i32;
                    }
                }
                {
                    let mut i = 0i32;
                    while (i < nch) {
                        let mut c = (model[(TABLE_CHILD + ((3i32 * b) + i)) as usize] as i32);
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(101i32 + k) as usize] =
                                    u32::reinterpret(f32::reinterpret(
                                        storage_0[(((s + PRE_X) + (c * 3i32)) + k) as usize],
                                    ));
                                private[(104i32 + k) as usize] =
                                    u32::reinterpret(f32::reinterpret(
                                        storage_0
                                            [((((s + 403i32) + PRE_F) + (c * 3i32)) + k) as usize],
                                    ));
                                private[(107i32 + k) as usize] =
                                    u32::reinterpret(f32::reinterpret(
                                        storage_0
                                            [((((s + 403i32) + PRE_N) + (c * 3i32)) + k) as usize],
                                    ));
                                k = k + 1i32;
                            }
                        }
                        accumulate_0(82i32, 101i32, 104i32, 107i32, 85i32, 88i32, private);
                        {
                            let mut k = 0i32;
                            while (k < 10i32) {
                                private[(91i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(91i32 + k) as usize])
                                        + f32::reinterpret(
                                            storage_0[((((s + 403i32) + PRE_J) + (c * 10i32)) + k)
                                                as usize],
                                        )),
                                );
                                k = k + 1i32;
                            }
                        }
                        i = i + 1i32;
                    }
                }
                {
                    let mut k = 0i32;
                    while (k < 3i32) {
                        storage_0[((((s + 403i32) + PRE_F) + (b * 3i32)) + k) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(85i32 + k) as usize]));
                        storage_0[((((s + 403i32) + PRE_N) + (b * 3i32)) + k) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(88i32 + k) as usize]));
                        k = k + 1i32;
                    }
                }
                {
                    let mut k = 0i32;
                    while (k < 10i32) {
                        storage_0[((((s + 403i32) + PRE_J) + (b * 10i32)) + k) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(91i32 + k) as usize]));
                        k = k + 1i32;
                    }
                }
            }
            sync_cube();
            L = L - 1i32;
        }
    }
    if (if (b >= 1i32) { (b < 31i32) } else { false }) {
        {
            let temp_15 = ((s + PRE_Q) + (b * 4i32));
            let temp_16 = (((s + 403i32) + PRE_F) + (b * 3i32));
            let temp_17 = (((s + 403i32) + PRE_N) + (b * 3i32));
            let temp_18 = (s + PRE_QSM);
            torques_0(b, temp_15, temp_16, temp_17, temp_18, model, storage_0)
        };
    }
    private[128i32 as usize] = u32::reinterpret(f32::reinterpret(
        storage_0[((s + PRE_Q) + (1i32 * 4i32)) as usize],
    ));
    private[129i32 as usize] = u32::reinterpret(f32::reinterpret(
        storage_0[(((s + PRE_Q) + (1i32 * 4i32)) + 1i32) as usize],
    ));
    private[130i32 as usize] = u32::reinterpret(f32::reinterpret(
        storage_0[(((s + PRE_Q) + (1i32 * 4i32)) + 2i32) as usize],
    ));
    private[131i32 as usize] = u32::reinterpret(f32::reinterpret(
        storage_0[(((s + PRE_Q) + (1i32 * 4i32)) + 3i32) as usize],
    ));
    if (if (b >= 2i32) { (b < 31i32) } else { false }) {
        let mut j = (model[(TABLE_DADR + b) as usize] as i32);
        let mut na = (model[(TABLE_NANC + b) as usize] as i32);
        {
            let mut k = 0i32;
            while (k < 10i32) {
                private[(144i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[((((s + 403i32) + PRE_J) + (b * 10i32)) + k) as usize],
                ));
                k = k + 1i32;
            }
        }
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[(110i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[(((s + PRE_W) + (b * 3i32)) + k) as usize],
                ));
                private[(113i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[(((s + PRE_V) + (b * 3i32)) + k) as usize],
                ));
                k = k + 1i32;
            }
        }
        {
            let mut a = 0i32;
            while (a < 12i32) {
                if (a < na) {
                    let mut k = (model[(TABLE_ANC + ((12i32 * b) + a)) as usize] as i32);
                    private[(132i32 + a) as usize] =
                        (model[(TABLE_DADR + k) as usize] as i32) as u32;
                    {
                        let mut t = 0i32;
                        while (t < 3i32) {
                            private[((154i32 + (a * 3i32)) + t) as usize] =
                                u32::reinterpret(f32::reinterpret(
                                    storage_0[(((s + PRE_W) + (k * 3i32)) + t) as usize],
                                ));
                            private[((190i32 + (a * 3i32)) + t) as usize] =
                                u32::reinterpret(f32::reinterpret(
                                    storage_0[(((s + PRE_V) + (k * 3i32)) + t) as usize],
                                ));
                            t = t + 1i32;
                        }
                    }
                }
                a = a + 1i32;
            }
        }
        apply_inertia_0(144i32, 110i32, 113i32, 122i32, 125i32, private);
        gpu_work[((storage_0[(s + PRE_M) as usize] as i32) + (((j * (j + 1i32)) / 2i32) + j))
            as usize] = u32::reinterpret(
            ((dot3_0(110i32, 122i32, private) + dot3_0(113i32, 125i32, private))
                + f32::reinterpret(model[(TABLE_ARMATURE + j) as usize])),
        );
        {
            let mut a = 0i32;
            while (a < 12i32) {
                if (a < na) {
                    gpu_work[((storage_0[(s + PRE_M) as usize] as i32)
                        + (((j * (j + 1i32)) / 2i32) + (private[(132i32 + a) as usize] as i32)))
                        as usize] = u32::reinterpret(
                        ({
                            let temp_19 = (154i32 + (a * 3i32));
                            dot3_0(temp_19, 122i32, private)
                        } + {
                            let temp_20 = (190i32 + (a * 3i32));
                            dot3_0(temp_20, 125i32, private)
                        }),
                    );
                }
                a = a + 1i32;
            }
        }
        {
            let mut t = 0i32;
            while (t < 6i32) {
                dof_motion_1(
                    1i32, t, 128i32, 38i32, 38i32, 116i32, 119i32, model, private,
                );
                gpu_work[((storage_0[(s + PRE_M) as usize] as i32)
                    + (((j * (j + 1i32)) / 2i32) + t)) as usize] = u32::reinterpret(
                    (dot3_0(116i32, 122i32, private) + dot3_0(119i32, 125i32, private)),
                );
                t = t + 1i32;
            }
        }
    }
    if (b == 1i32) {
        {
            let mut k = 0i32;
            while (k < 10i32) {
                private[(226i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[((((s + 403i32) + PRE_J) + (1i32 * 10i32)) + k) as usize],
                ));
                k = k + 1i32;
            }
        }
        {
            let mut j = 0i32;
            while (j < 6i32) {
                dof_motion_1(
                    1i32, j, 128i32, 38i32, 38i32, 110i32, 113i32, model, private,
                );
                apply_inertia_0(226i32, 110i32, 113i32, 122i32, 125i32, private);
                {
                    let mut i = 0i32;
                    while (i <= j) {
                        dof_motion_1(
                            1i32, i, 128i32, 38i32, 38i32, 116i32, 119i32, model, private,
                        );
                        gpu_work[((storage_0[(s + PRE_M) as usize] as i32)
                            + (((j * (j + 1i32)) / 2i32) + i))
                            as usize] = u32::reinterpret(
                            ((dot3_0(116i32, 122i32, private) + dot3_0(119i32, 125i32, private))
                                + (if (i == j) {
                                    f32::reinterpret(model[(TABLE_ARMATURE + j) as usize])
                                } else {
                                    0f32
                                })),
                        );
                        i = i + 1i32;
                    }
                }
                j = j + 1i32;
            }
        }
    }
    sync_cube();
    {
        let mut i0 = 0i32;
        while (i0 < 35i32) {
            let mut i = (i0 + lane);
            let mut clamp = false;
            if (i < 35i32) {
                let mut act = 0f32;
                if (i >= 6i32) {
                    act = ((f32::reinterpret(model[(TABLE_KP + i) as usize])
                        * (f32::reinterpret(storage_1[(ctrl + (i - 6i32)) as usize])
                            - f32::reinterpret(
                                storage_0[((s + PRE_QPOS) + (i + 1i32)) as usize],
                            )))
                        - (f32::reinterpret(model[(TABLE_KV + i) as usize])
                            * f32::reinterpret(storage_0[((s + PRE_QVEL) + i) as usize])));
                    act = min(
                        max(act, (-f32::reinterpret(model[(TABLE_FRCLIM + i) as usize]))),
                        f32::reinterpret(model[(TABLE_FRCLIM + i) as usize]),
                    );
                    clamp = (if (act <= (-f32::reinterpret(model[(TABLE_FRCLIM + i) as usize]))) {
                        true
                    } else {
                        (act >= f32::reinterpret(model[(TABLE_FRCLIM + i) as usize]))
                    });
                }
                storage_0[((s + PRE_QSM) + i) as usize] = u32::reinterpret(
                    (act - f32::reinterpret(storage_0[((s + PRE_QSM) + i) as usize])),
                );
            }
            if (rec != NULL) {
                let mut bal = ballot(clamp);
                if (lane == 0i32) {
                    {
                        let temp_21 = f32::reinterpret(bal);
                        storage_2[((rec + 4i32) + (i0 >> 5i32)) as usize] =
                            u32::reinterpret(temp_21);
                        temp_21
                    };
                }
            }
            i0 = (i0 + 32i32);
        }
    }
    sync_cube();
    {
        let mut i = lane;
        while (i < 35i32) {
            storage_0[((s + PRE_QACC0) + i) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[((s + PRE_QSM) + i) as usize]));
            i = (i + 32i32);
        }
    }
    sync_cube();
    {
        let temp_22 = (storage_0[(s + PRE_M) as usize] as i32);
        let temp_23 = ((s + 403i32) + PRE_L);
        chol_tree_factor_0(temp_22, temp_23, 1i32, lane, gpu_work, storage_0)
    };
    {
        let temp_24 = ((s + 403i32) + PRE_L);
        let temp_25 = (s + PRE_QACC0);
        chol_tree_solve_0(temp_24, temp_25, lane, storage_0)
    };
    sync_cube();
    geom_poses_0(s, lane, model, storage_0);
    sync_cube();
    {
        let mut lanes_below = ((1u32 << (lane as u32)) - 1u32);
        {
            let temp_26 = ((s + 403i32) + PRE_GQ);
            zaxis_rn_0(temp_26, 236i32, storage_0, private)
        };
        let mut ncand = 0i32;
        {
            let mut k = 0i32;
            while (k < ((502i32 + 31i32) / 32i32)) {
                let mut pr = (lane + (32i32 * k));
                let mut keep = false;
                if (pr < 502i32) {
                    let mut g1 = ((model[(TABLE_PWORD + pr) as usize] & 255u32) as i32);
                    let mut g2 =
                        (((model[(TABLE_PWORD + pr) as usize] >> (8i32 as u32)) & 255u32) as i32);
                    private[239i32 as usize] = u32::reinterpret(
                        (f32::reinterpret(
                            storage_0[(((s + 403i32) + PRE_GX) + (g2 * 3i32)) as usize],
                        ) - f32::reinterpret(
                            storage_0[(((s + 403i32) + PRE_GX) + (g1 * 3i32)) as usize],
                        )),
                    );
                    private[240i32 as usize] = u32::reinterpret(
                        (f32::reinterpret(
                            storage_0[((((s + 403i32) + PRE_GX) + (g2 * 3i32)) + 1i32) as usize],
                        ) - f32::reinterpret(
                            storage_0[((((s + 403i32) + PRE_GX) + (g1 * 3i32)) + 1i32) as usize],
                        )),
                    );
                    private[241i32 as usize] = u32::reinterpret(
                        (f32::reinterpret(
                            storage_0[((((s + 403i32) + PRE_GX) + (g2 * 3i32)) + 2i32) as usize],
                        ) - f32::reinterpret(
                            storage_0[((((s + 403i32) + PRE_GX) + (g1 * 3i32)) + 2i32) as usize],
                        )),
                    );
                    if ((((model[(TABLE_PWORD + pr) as usize] >> (29i32 as u32)) & 1u32) as i32)
                        != 0i32)
                    {
                        let mut n = 236i32;
                        keep = (dot3_0(239i32, n, private)
                            <= fma(
                                f32::reinterpret(model[(TABLE_GRBOUND + g2) as usize]),
                                (1f32 + 9.99999974e-6f32),
                                9.99999997e-7f32,
                            ));
                    } else {
                        let mut rb = (f32::reinterpret(model[(TABLE_GRBOUND + g1) as usize])
                            + f32::reinterpret(model[(TABLE_GRBOUND + g2) as usize]));
                        keep = (dot3_0(239i32, 239i32, private)
                            <= fma((rb * rb), (1f32 + 9.99999974e-6f32), 9.99999996e-13f32));
                    }
                }
                let mut bal = ballot(keep);
                if keep {
                    storage_0[(((s + 403i32) + PRE_CAND) + (ncand + __popc((bal & lanes_below))))
                        as usize] = (pr as u16) as u32;
                }
                ncand = (ncand + __popc(bal));
                k = k + 1i32;
            }
        }
        sync_cube();
        {
            let mut i = lane;
            while (i < ncand) {
                {
                    let temp_27 =
                        ((storage_0[(((s + 403i32) + PRE_CAND) + i) as usize] as u16) as i32);
                    collide_pair_0(s, temp_27, atomics, gpu_work, model, storage_0)
                };
                i = (i + 32i32);
            }
        }
    }
    sync_cube();
    if (if (lane == 0i32) {
        (atomics[0i32 as usize].load() > 64i32)
    } else {
        false
    }) {
        atomics[1i32 as usize].store((atomics[1i32 as usize].load() | 4i32));
    }
    let mut ncon = {
        let temp_28 = min(atomics[0i32 as usize].load(), 64i32);
        uniform_int_0(temp_28, 7i32)
    };
    {
        {
            let mut h = 0i32;
            while (h < 2i32) {
                let mut i = (lane + (32i32 * h));
                let mut c = (lane + (32i32 * h));
                private[(254i32 + h) as usize] = (if (i < 35i32) {
                    (model[(TABLE_DOFBODY + i) as usize] as i32)
                } else {
                    0i32
                }) as u32;
                if ((private[(254i32 + h) as usize] as i32) == 1i32) {
                    {
                        let temp_29 = (242i32 + (h * 3i32));
                        let temp_30 = (248i32 + (h * 3i32));
                        dof_motion_1(
                            1i32, i, 128i32, 38i32, 38i32, temp_29, temp_30, model, private,
                        )
                    };
                } else {
                    if ((private[(254i32 + h) as usize] as i32) >= 2i32) {
                        {
                            let mut t = 0i32;
                            while (t < 3i32) {
                                private[((242i32 + (h * 3i32)) + t) as usize] =
                                    u32::reinterpret(f32::reinterpret(
                                        storage_0[(((s + PRE_W)
                                            + ((private[(254i32 + h) as usize] as i32) * 3i32))
                                            + t)
                                            as usize],
                                    ));
                                private[((248i32 + (h * 3i32)) + t) as usize] =
                                    u32::reinterpret(f32::reinterpret(
                                        storage_0[(((s + PRE_V)
                                            + ((private[(254i32 + h) as usize] as i32) * 3i32))
                                            + t)
                                            as usize],
                                    ));
                                t = t + 1i32;
                            }
                        }
                    }
                }
                let mut pr = (if (c < ncon) {
                    (storage_0[((s + PRE_CON_PAIR) + c) as usize] as i32)
                } else {
                    0i32
                });
                private[(256i32 + h) as usize] = model[(TABLE_ANCMASK
                    + (model[(TABLE_GBODY + ((model[(TABLE_PWORD + pr) as usize] & 255u32) as i32))
                        as usize] as i32))
                    as usize];
                private[(258i32 + h) as usize] = model[(TABLE_ANCMASK
                    + (model[(TABLE_GBODY
                        + (((model[(TABLE_PWORD + pr) as usize] >> (8i32 as u32)) & 255u32) as i32))
                        as usize] as i32))
                    as usize];
                h = h + 1i32;
            }
        }
        {
            let mut c = 0i32;
            while (c < ncon) {
                let mut m1 = plane_shuffle(
                    (if (c < 32i32) {
                        private[256i32 as usize]
                    } else {
                        private[257i32 as usize]
                    }),
                    ((c & 31i32) as u32),
                );
                let mut m2 = plane_shuffle(
                    (if (c < 32i32) {
                        private[258i32 as usize]
                    } else {
                        private[259i32 as usize]
                    }),
                    ((c & 31i32) as u32),
                );
                {
                    let mut t = 0i32;
                    while (t < 3i32) {
                        private[(260i32 + t) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_work[(((storage_0[(s + PRE_CON_POS) as usize] as i32) + (c * 3i32))
                                + t) as usize],
                        ));
                        t = t + 1i32;
                    }
                }
                {
                    let mut t = 0i32;
                    while (t < 9i32) {
                        private[(263i32 + t) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_work[(((storage_0[(s + PRE_CON_FRAME) as usize] as i32)
                                + (c * 9i32))
                                + t) as usize],
                        ));
                        t = t + 1i32;
                    }
                }
                let mut base = 0i32;
                {
                    let mut h = 0i32;
                    while (h < 2i32) {
                        let mut i = (lane + (32i32 * h));
                        let mut bi = (private[(254i32 + h) as usize] as i32);
                        let mut in2 = (((m2 >> (bi as u32)) & (1i32 as u32)) as i32);
                        let mut in1 = (((m1 >> (bi as u32)) & (1i32 as u32)) as i32);
                        let mut on = (if (i < 35i32) { (in1 != in2) } else { false });
                        let mut bal = ballot(on);
                        if on {
                            let mut k = (base + __popc((bal & ((1u32 << (lane as u32)) - 1u32))));
                            {
                                let mut t = 0i32;
                                while (t < 3i32) {
                                    private[(272i32 + t) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[(260i32 + t) as usize])
                                            - f32::reinterpret(private[(38i32 + t) as usize])),
                                    );
                                    t = t + 1i32;
                                }
                            }
                            {
                                let temp_31 = (242i32 + (h * 3i32));
                                cross_3(temp_31, 272i32, 275i32, private)
                            };
                            let mut sg = (if (in2 != 0i32) { 1f32 } else { (-1f32) });
                            {
                                let mut t = 0i32;
                                while (t < 3i32) {
                                    private[(278i32 + t) as usize] = u32::reinterpret(
                                        (sg * (f32::reinterpret(
                                            private[((248i32 + (h * 3i32)) + t) as usize],
                                        ) + f32::reinterpret(
                                            private[(275i32 + t) as usize],
                                        ))),
                                    );
                                    t = t + 1i32;
                                }
                            }
                            {
                                let mut dd = 0i32;
                                while (dd < 3i32) {
                                    gpu_work[((((storage_0[(s + PRE_CON_J) as usize] as i32)
                                        + (c * 48i32))
                                        + (dd * 16i32))
                                        + k)
                                        as usize] = u32::reinterpret({
                                        let temp_32 = (263i32 + (3i32 * dd));
                                        dot3_0(temp_32, 278i32, private)
                                    });
                                    dd = dd + 1i32;
                                }
                            }
                            gpu_work[(((storage_0[(s + PRE_CON_DOF) as usize] as i32)
                                + (c * 16i32))
                                + k) as usize] = (i as u8) as u32;
                        }
                        base = (base + __popc(bal));
                        h = h + 1i32;
                    }
                }
                if (lane == 0i32) {
                    storage_0[((s + PRE_CON_ND) + c) as usize] = (base) as u32;
                }
                c = c + 1i32;
            }
        }
        {
            let mut h = 0i32;
            while (h < 2i32) {
                if ((lane + (32i32 * h)) < ncon) {
                    let temp_34 = {
                        let temp_33 =
                            (private[(256i32 + h) as usize] ^ private[(258i32 + h) as usize]);
                        support_mask_0(temp_33)
                    };
                    gpu_work[((storage_0[(s + PRE_CON_MASK) as usize] as i32)
                        + ((lane + (32i32 * h)) * 2i32)) as usize] = temp_34 as u32;
                    gpu_work[(((storage_0[(s + PRE_CON_MASK) as usize] as i32)
                        + ((lane + (32i32 * h)) * 2i32))
                        + 1i32) as usize] = (temp_34 >> 32u64) as u32;
                }
                h = h + 1i32;
            }
        }
    }
    sync_cube();
    let mut below = ((1u32 << (lane as u32)) - 1u32);
    let mut ndof = 0i32;
    {
        let mut i0 = 0i32;
        while (i0 < 35i32) {
            let mut i = (i0 + lane);
            let mut on = (if (i < 35i32) {
                (f32::reinterpret(model[(TABLE_FLOSS + i) as usize]) > 0f32)
            } else {
                false
            });
            let mut bal = ballot(on);
            if on {
                let mut r = (ndof + __popc((bal & below)));
                gpu_work[((storage_0[(s + PRE_EFC_KIND) as usize] as i32) + r) as usize] =
                    (0i32 as u8) as u32;
                gpu_work[((storage_0[(s + PRE_EFC_A) as usize] as i32) + r) as usize] =
                    (i as u8) as u32;
                gpu_work[((storage_0[(s + PRE_EFC_B) as usize] as i32) + r) as usize] =
                    (1i32 as i8) as u32;
            }
            ndof = (ndof + __popc(bal));
            i0 = (i0 + 32i32);
        }
    }
    {
        let mut i0 = 0i32;
        while (i0 < 35i32) {
            let mut i = min((i0 + lane), (35i32 - 1i32));
            {
                let temp_35 = f32::reinterpret(storage_0[((s + PRE_QPOS) + (i + 1i32)) as usize]);
                limit_dists_0(i, temp_35, 281i32, 282i32, model, private)
            };
            let mut on = (if (if (if ((i0 + lane) < 35i32) {
                (i >= 6i32)
            } else {
                false
            }) {
                (f32::reinterpret(model[(TABLE_JLIM + i) as usize]) != 0f32)
            } else {
                false
            }) {
                (min(
                    f32::reinterpret(private[281i32 as usize]),
                    f32::reinterpret(private[282i32 as usize]),
                ) < 0f32)
            } else {
                false
            });
            let mut bal = ballot(on);
            if on {
                let mut r = (ndof + __popc((bal & below)));
                gpu_work[((storage_0[(s + PRE_EFC_KIND) as usize] as i32) + r) as usize] =
                    (1i32 as u8) as u32;
                gpu_work[((storage_0[(s + PRE_EFC_A) as usize] as i32) + r) as usize] =
                    (i as u8) as u32;
                gpu_work[((storage_0[(s + PRE_EFC_B) as usize] as i32) + r) as usize] =
                    ((if (f32::reinterpret(private[281i32 as usize])
                        < f32::reinterpret(private[282i32 as usize]))
                    {
                        1i32
                    } else {
                        (-1i32)
                    }) as i8) as u32;
            }
            ndof = (ndof + __popc(bal));
            i0 = (i0 + 32i32);
        }
    }
    {
        let temp_36 = (s + PRE_QVEL);
        con_jv_0(s, temp_36, lane, atomics, gpu_work, storage_0)
    };
    let mut ntri = 0i32;
    {
        let mut j0 = 0i32;
        while (j0 < (ndof + ncon)) {
            let mut j = (j0 + lane);
            let mut c = (j - ndof);
            let mut con = (if (c >= 0i32) { (c < ncon) } else { false });
            let mut tri = (if con {
                ((storage_0[((s + PRE_CON_DIM) + c) as usize] as i32) == 3i32)
            } else {
                false
            });
            let mut b3 = ballot(tri);
            let mut r0 = ((ndof + c) + (3i32 * (ntri + __popc((b3 & below)))));
            ntri = (ntri + __popc(b3));
            if (j < (ndof + ncon)) {
                let mut sref = NULL.runtime();
                let mut simp = NULL.runtime();
                let mut iw = 0f32;
                let mut pos = 0f32;
                let mut mu = 0f32;
                let mut i = 0i32;
                if (!con) {
                    i = ((gpu_work[((storage_0[(s + PRE_EFC_A) as usize] as i32) + j) as usize]
                        as u8) as i32);
                    let mut fl = (((gpu_work
                        [((storage_0[(s + PRE_EFC_KIND) as usize] as i32) + j) as usize]
                        as u8) as i32)
                        == 0i32);
                    {
                        let temp_37 =
                            f32::reinterpret(storage_0[((s + PRE_QPOS) + (i + 1i32)) as usize]);
                        limit_dists_0(i, temp_37, 283i32, 284i32, model, private)
                    };
                    iw = f32::reinterpret(model[(TABLE_DINVW + i) as usize]);
                    pos = (if fl {
                        0f32
                    } else {
                        min(
                            f32::reinterpret(private[283i32 as usize]),
                            f32::reinterpret(private[284i32 as usize]),
                        )
                    });
                    sref = (if fl { TABLE_DSOLREF } else { TABLE_JSOLREF });
                    simp = (if fl { TABLE_DSOLIMP } else { TABLE_JSOLIMP });
                } else {
                    let mut pr = (storage_0[((s + PRE_CON_PAIR) + c) as usize] as i32);
                    mu = f32::reinterpret(storage_0[((s + PRE_CON_MU) + c) as usize]);
                    iw = contact_invw_0(pr, mu, model);
                    pos = f32::reinterpret(
                        gpu_work[((storage_0[(s + PRE_CON_DIST) as usize] as i32) + c) as usize],
                    );
                    sref = ((TABLE_PSET
                        + (8i32
                            * (((model[(TABLE_PWORD + pr) as usize] >> (16i32 as u32)) & 255u32)
                                as i32)))
                        + 1i32);
                    simp = ((TABLE_PSET
                        + (8i32
                            * (((model[(TABLE_PWORD + pr) as usize] >> (16i32 as u32)) & 255u32)
                                as i32)))
                        + 3i32);
                }
                kbimp_0(sref, simp, pos, h, 285i32, 286i32, 287i32, model, private);
                let mut D = {
                    let temp_38 = f32::reinterpret(private[287i32 as usize]);
                    efc_D_0(iw, temp_38)
                };
                if (!con) {
                    gpu_work[((storage_0[(s + PRE_EFC_D) as usize] as i32) + j) as usize] =
                        u32::reinterpret(D);
                    gpu_work[((storage_0[(s + PRE_EFC_AREF) as usize] as i32) + j) as usize] =
                        u32::reinterpret(
                            ((((-f32::reinterpret(private[285i32 as usize]))
                                * f32::reinterpret(private[287i32 as usize]))
                                * pos)
                                - (f32::reinterpret(private[286i32 as usize])
                                    * ((((gpu_work[((storage_0[(s + PRE_EFC_B) as usize] as i32)
                                        + j)
                                        as usize] as i8)
                                        as i32) as f32)
                                        * f32::reinterpret(
                                            storage_0[((s + PRE_QVEL) + i) as usize],
                                        )))),
                        );
                } else {
                    let mut nr = max(0i32, min((if tri { 4i32 } else { 1i32 }), (192i32 - r0)));
                    storage_0[((s + PRE_CON_ROW) + c) as usize] = (r0) as u32;
                    storage_0[((s + PRE_CON_NROW) + c) as usize] = (nr) as u32;
                    {
                        let mut t = 0i32;
                        while (t < 4i32) {
                            if (t >= nr) {
                                break;
                            }
                            let mut sg = (if ((t & 1i32) != 0i32) { (-1f32) } else { 1f32 });
                            let mut vel = (if tri {
                                (f32::reinterpret(
                                    storage_0[(((s + 403i32) + PRE_CON_DOT) + (c * 3i32)) as usize],
                                ) + ((sg * mu)
                                    * f32::reinterpret(
                                        storage_0[((((s + 403i32) + PRE_CON_DOT) + (c * 3i32))
                                            + (1i32 + (t >> 1i32)))
                                            as usize],
                                    )))
                            } else {
                                f32::reinterpret(
                                    storage_0[(((s + 403i32) + PRE_CON_DOT) + (c * 3i32)) as usize],
                                )
                            });
                            gpu_work[((storage_0[(s + PRE_EFC_KIND) as usize] as i32) + (r0 + t))
                                as usize] = ((if tri { 2i32 } else { 3i32 }) as u8) as u32;
                            gpu_work[((storage_0[(s + PRE_EFC_A) as usize] as i32) + (r0 + t))
                                as usize] = (c as u8) as u32;
                            gpu_work[((storage_0[(s + PRE_EFC_B) as usize] as i32) + (r0 + t))
                                as usize] = (t as i8) as u32;
                            gpu_work[((storage_0[(s + PRE_EFC_D) as usize] as i32) + (r0 + t))
                                as usize] = u32::reinterpret(D);
                            gpu_work[((storage_0[(s + PRE_EFC_AREF) as usize] as i32) + (r0 + t))
                                as usize] = u32::reinterpret(
                                ((((-f32::reinterpret(private[285i32 as usize]))
                                    * f32::reinterpret(private[287i32 as usize]))
                                    * pos)
                                    - (f32::reinterpret(private[286i32 as usize]) * vel)),
                            );
                            t = t + 1i32;
                        }
                    }
                }
            }
            j0 = (j0 + 32i32);
        }
    }
    if (lane == 0i32) {
        let mut need = ((ndof + ncon) + (3i32 * ntri));
        if (need > 192i32) {
            atomics[1i32 as usize].store((atomics[1i32 as usize].load() | 16i32));
        }
        storage_0[(s + PRE_NEFC) as usize] = (min(need, 192i32)) as u32;
        storage_0[(s + PRE_NEFC_DOF) as usize] = (ndof) as u32;
    }
    sync_cube();
    if (rec != NULL) {
        {
            let mut i = lane;
            while (i < ((64i32 + 1i32) / 2i32)) {
                let mut e0 = (if ((2i32 * i) < ncon) {
                    (((storage_0[((s + PRE_CON_PAIR) + (2i32 * i)) as usize] as i32) as u32)
                        | (((storage_0[((s + PRE_CON_SLOT) + (2i32 * i)) as usize] as u8) as u32)
                            << (9i32 as u32)))
                } else {
                    65535u32
                });
                let mut e1 = (if (((2i32 * i) + 1i32) < ncon) {
                    (((storage_0[((s + PRE_CON_PAIR) + ((2i32 * i) + 1i32)) as usize] as i32)
                        as u32)
                        | (((storage_0[((s + PRE_CON_SLOT) + ((2i32 * i) + 1i32)) as usize] as u8)
                            as u32)
                            << (9i32 as u32)))
                } else {
                    65535u32
                });
                {
                    let temp_39 = f32::reinterpret((e0 | (e1 << (16i32 as u32))));
                    storage_2[((rec + 12i32) + i) as usize] = u32::reinterpret(temp_39);
                    temp_39
                };
                i = (i + 32i32);
            }
        }
    }
}

#[cube]
fn tape_put_0(
    dst: i32,
    src: i32,
    n: i32,
    end: i32,
    lane: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    {
        let mut i = lane;
        while (i < end) {
            {
                let temp_1 = (if (i < n) {
                    f32::reinterpret(storage_1[(src + i) as usize])
                } else {
                    0f32
                });
                storage_0[(dst + i) as usize] = u32::reinterpret(temp_1);
                temp_1
            };
            i = (i + 32i32);
        }
    }
}

#[cube]
fn fwd_body_0(
    b: i32,
    Qp: i32,
    Xp: i32,
    Wp: i32,
    Vp: i32,
    ALp: i32,
    Ap: i32,
    qpos: i32,
    qvel: i32,
    qacc: i32,
    Q: i32,
    X: i32,
    W: i32,
    V: i32,
    AL: i32,
    A: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(8usize);
    let private = private_mem.as_mut_slice();
    let mut c_returned = false;
    if (b == 1i32) {
        let mut n = (1.0f32
            / fma(
                f32::reinterpret(storage_1[(qpos + 6i32) as usize]),
                f32::reinterpret(storage_1[(qpos + 6i32) as usize]),
                fma(
                    f32::reinterpret(storage_1[(qpos + 5i32) as usize]),
                    f32::reinterpret(storage_1[(qpos + 5i32) as usize]),
                    fma(
                        f32::reinterpret(storage_1[(qpos + 3i32) as usize]),
                        f32::reinterpret(storage_1[(qpos + 3i32) as usize]),
                        (f32::reinterpret(storage_1[(qpos + 4i32) as usize])
                            * f32::reinterpret(storage_1[(qpos + 4i32) as usize])),
                    ),
                ),
            )
            .sqrt());
        {
            let mut k = 0i32;
            while (k < 4i32) {
                storage_0[(Q + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_1[(qpos + (3i32 + k)) as usize]) * n),
                );
                k = k + 1i32;
            }
        }
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_0[(X + k) as usize] =
                    u32::reinterpret(f32::reinterpret(storage_1[(qpos + k) as usize]));
                storage_0[(V + k) as usize] =
                    u32::reinterpret(f32::reinterpret(storage_1[(qvel + k) as usize]));
                storage_0[(A + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_1[(qacc + k) as usize])
                        - f32::reinterpret(model[(TABLE_GRAV + k) as usize])),
                );
                k = k + 1i32;
            }
        }
        {
            let temp_1 = (qvel + 3i32);
            qrot_rn_0(Q, temp_1, W, storage_0, storage_1)
        };
        {
            let temp_2 = (qacc + 3i32);
            qrot_rn_0(Q, temp_2, AL, storage_0, storage_1)
        };
        c_returned = true;
    }
    if !c_returned {
        {
            let temp_3 = (TABLE_QUAT + (4i32 * b));
            let temp_4 = (TABLE_POS + (3i32 * b));
            fwd_hinge_pos_0(Qp, Xp, temp_3, temp_4, 0i32, X, model, storage_0, private)
        };
        let mut ang = f32::reinterpret(
            storage_1[(qpos + (model[(TABLE_QADR + b) as usize] as i32)) as usize],
        );
        let mut qd = f32::reinterpret(
            storage_1[(qvel + (model[(TABLE_DADR + b) as usize] as i32)) as usize],
        );
        let mut qdd = f32::reinterpret(
            storage_1[(qacc + (model[(TABLE_DADR + b) as usize] as i32)) as usize],
        );
        {
            let temp_5 = (TABLE_AXIS + (3i32 * b));
            fwd_hinge_rot_0(ang, temp_5, 4i32, model, private)
        };
        {
            let temp_6 = (TABLE_AXIS + (3i32 * b));
            fwd_hinge_rest_0(
                0i32, 4i32, temp_6, qd, qdd, Xp, Wp, Vp, ALp, Ap, Q, X, W, V, AL, A, model,
                private, storage_0,
            )
        };
    }
}

#[cube]
fn qrot_rn_0(q: i32, v: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut tx = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 2i32) as usize]),
            f32::reinterpret(storage_1[(v + 2i32) as usize]),
            (-(f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_1[(v + 1i32) as usize]))),
        ));
    let mut ty = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 3i32) as usize]),
            f32::reinterpret(storage_1[v as usize]),
            (-(f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_1[(v + 2i32) as usize]))),
        ));
    let mut tz = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 1i32) as usize]),
            f32::reinterpret(storage_1[(v + 1i32) as usize]),
            (-(f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_1[v as usize]))),
        ));
    storage_0[o as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 3i32) as usize])),
        ty,
        fma(
            f32::reinterpret(storage_0[(q + 2i32) as usize]),
            tz,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                tx,
                f32::reinterpret(storage_1[v as usize]),
            ),
        ),
    ));
    storage_0[(o + 1i32) as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 1i32) as usize])),
        tz,
        fma(
            f32::reinterpret(storage_0[(q + 3i32) as usize]),
            tx,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                ty,
                f32::reinterpret(storage_1[(v + 1i32) as usize]),
            ),
        ),
    ));
    storage_0[(o + 2i32) as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 2i32) as usize])),
        tx,
        fma(
            f32::reinterpret(storage_0[(q + 1i32) as usize]),
            ty,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                tz,
                f32::reinterpret(storage_1[(v + 2i32) as usize]),
            ),
        ),
    ));
}

#[cube]
fn fwd_hinge_pos_0(
    Qp: i32,
    Xp: i32,
    qb: i32,
    pb: i32,
    q0: i32,
    X: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    qmul_rn_0(Qp, qb, q0, model, storage_0, storage_1);
    qrot_rn_1(Qp, pb, 0i32, model, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(X + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(Xp + k) as usize])
                    + f32::reinterpret(private[k as usize])),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn qmul_rn_0(a: i32, b: i32, o: i32, model: &[u32], storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut w = fma(
        (-f32::reinterpret(storage_0[(a + 3i32) as usize])),
        f32::reinterpret(model[(b + 3i32) as usize]),
        fma(
            (-f32::reinterpret(storage_0[(a + 2i32) as usize])),
            f32::reinterpret(model[(b + 2i32) as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(model[b as usize]),
                (-(f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(model[(b + 1i32) as usize]))),
            ),
        ),
    );
    let mut x = fma(
        (-f32::reinterpret(storage_0[(a + 3i32) as usize])),
        f32::reinterpret(model[(b + 2i32) as usize]),
        fma(
            f32::reinterpret(storage_0[(a + 2i32) as usize]),
            f32::reinterpret(model[(b + 3i32) as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(model[(b + 1i32) as usize]),
                (f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(model[b as usize])),
            ),
        ),
    );
    let mut y = fma(
        f32::reinterpret(storage_0[(a + 3i32) as usize]),
        f32::reinterpret(model[(b + 1i32) as usize]),
        fma(
            f32::reinterpret(storage_0[(a + 2i32) as usize]),
            f32::reinterpret(model[b as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(model[(b + 2i32) as usize]),
                (-(f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(model[(b + 3i32) as usize]))),
            ),
        ),
    );
    let mut z = fma(
        f32::reinterpret(storage_0[(a + 3i32) as usize]),
        f32::reinterpret(model[b as usize]),
        fma(
            (-f32::reinterpret(storage_0[(a + 2i32) as usize])),
            f32::reinterpret(model[(b + 1i32) as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(model[(b + 3i32) as usize]),
                (f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(model[(b + 2i32) as usize])),
            ),
        ),
    );
    storage_1[o as usize] = u32::reinterpret(w);
    storage_1[(o + 1i32) as usize] = u32::reinterpret(x);
    storage_1[(o + 2i32) as usize] = u32::reinterpret(y);
    storage_1[(o + 3i32) as usize] = u32::reinterpret(z);
}

#[cube]
fn qrot_rn_1(q: i32, v: i32, o: i32, model: &[u32], storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut tx = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 2i32) as usize]),
            f32::reinterpret(model[(v + 2i32) as usize]),
            (-(f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(model[(v + 1i32) as usize]))),
        ));
    let mut ty = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 3i32) as usize]),
            f32::reinterpret(model[v as usize]),
            (-(f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(model[(v + 2i32) as usize]))),
        ));
    let mut tz = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 1i32) as usize]),
            f32::reinterpret(model[(v + 1i32) as usize]),
            (-(f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(model[v as usize]))),
        ));
    storage_1[o as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 3i32) as usize])),
        ty,
        fma(
            f32::reinterpret(storage_0[(q + 2i32) as usize]),
            tz,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                tx,
                f32::reinterpret(model[v as usize]),
            ),
        ),
    ));
    storage_1[(o + 1i32) as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 1i32) as usize])),
        tz,
        fma(
            f32::reinterpret(storage_0[(q + 3i32) as usize]),
            tx,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                ty,
                f32::reinterpret(model[(v + 1i32) as usize]),
            ),
        ),
    ));
    storage_1[(o + 2i32) as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 2i32) as usize])),
        tx,
        fma(
            f32::reinterpret(storage_0[(q + 1i32) as usize]),
            ty,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                tz,
                f32::reinterpret(model[(v + 2i32) as usize]),
            ),
        ),
    ));
}

#[cube]
fn fwd_hinge_rot_0(ang: f32, ax: i32, ha: i32, model: &[u32], storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(2usize);
    let private = private_mem.as_mut_slice();
    {
        private[0i32 as usize] = u32::reinterpret(f32::sin((0.5f32 * ang)));
        private[1i32 as usize] = u32::reinterpret(f32::cos((0.5f32 * ang)));
    }
    storage_0[ha as usize] = u32::reinterpret(f32::reinterpret(private[1i32 as usize]));
    storage_0[(ha + 1i32) as usize] = u32::reinterpret(
        (f32::reinterpret(private[0i32 as usize]) * f32::reinterpret(model[ax as usize])),
    );
    storage_0[(ha + 2i32) as usize] = u32::reinterpret(
        (f32::reinterpret(private[0i32 as usize]) * f32::reinterpret(model[(ax + 1i32) as usize])),
    );
    storage_0[(ha + 3i32) as usize] = u32::reinterpret(
        (f32::reinterpret(private[0i32 as usize]) * f32::reinterpret(model[(ax + 2i32) as usize])),
    );
}

#[cube]
fn fwd_hinge_rest_0(
    q0: i32,
    ha: i32,
    ax: i32,
    qd: f32,
    qdd: f32,
    Xp: i32,
    Wp: i32,
    Vp: i32,
    ALp: i32,
    Ap: i32,
    Q: i32,
    X: i32,
    W: i32,
    V: i32,
    AL: i32,
    A: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(18usize);
    let private = private_mem.as_mut_slice();
    qmul_rn_1(q0, ha, Q, storage_0, storage_1);
    qrot_rn_1(Q, ax, 0i32, model, storage_1, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(6i32 + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[(X + k) as usize])
                    - f32::reinterpret(storage_1[(Xp + k) as usize])),
            );
            private[(3i32 + k) as usize] =
                u32::reinterpret((f32::reinterpret(private[k as usize]) * qd));
            storage_1[(W + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[(Wp + k) as usize])
                    + f32::reinterpret(private[(3i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_rn_0(Wp, 6i32, 9i32, storage_1, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(V + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[(Vp + k) as usize])
                    + f32::reinterpret(private[(9i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_rn_0(Wp, 3i32, 9i32, storage_1, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(AL + k) as usize] = u32::reinterpret(
                (fma(
                    f32::reinterpret(private[k as usize]),
                    qdd,
                    f32::reinterpret(storage_1[(ALp + k) as usize]),
                ) + f32::reinterpret(private[(9i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_rn_0(ALp, 6i32, 9i32, storage_1, private);
    cross_rn_0(Wp, 6i32, 15i32, storage_1, private);
    cross_rn_0(Wp, 15i32, 12i32, storage_1, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(A + k) as usize] = u32::reinterpret(
                ((f32::reinterpret(storage_1[(Ap + k) as usize])
                    + f32::reinterpret(private[(9i32 + k) as usize]))
                    + f32::reinterpret(private[(12i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn qmul_rn_1(a: i32, b: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut w = fma(
        (-f32::reinterpret(storage_0[(a + 3i32) as usize])),
        f32::reinterpret(storage_0[(b + 3i32) as usize]),
        fma(
            (-f32::reinterpret(storage_0[(a + 2i32) as usize])),
            f32::reinterpret(storage_0[(b + 2i32) as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(storage_0[b as usize]),
                (-(f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(storage_0[(b + 1i32) as usize]))),
            ),
        ),
    );
    let mut x = fma(
        (-f32::reinterpret(storage_0[(a + 3i32) as usize])),
        f32::reinterpret(storage_0[(b + 2i32) as usize]),
        fma(
            f32::reinterpret(storage_0[(a + 2i32) as usize]),
            f32::reinterpret(storage_0[(b + 3i32) as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(storage_0[(b + 1i32) as usize]),
                (f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(storage_0[b as usize])),
            ),
        ),
    );
    let mut y = fma(
        f32::reinterpret(storage_0[(a + 3i32) as usize]),
        f32::reinterpret(storage_0[(b + 1i32) as usize]),
        fma(
            f32::reinterpret(storage_0[(a + 2i32) as usize]),
            f32::reinterpret(storage_0[b as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(storage_0[(b + 2i32) as usize]),
                (-(f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(storage_0[(b + 3i32) as usize]))),
            ),
        ),
    );
    let mut z = fma(
        f32::reinterpret(storage_0[(a + 3i32) as usize]),
        f32::reinterpret(storage_0[b as usize]),
        fma(
            (-f32::reinterpret(storage_0[(a + 2i32) as usize])),
            f32::reinterpret(storage_0[(b + 1i32) as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(storage_0[(b + 3i32) as usize]),
                (f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(storage_0[(b + 2i32) as usize])),
            ),
        ),
    );
    storage_1[o as usize] = u32::reinterpret(w);
    storage_1[(o + 1i32) as usize] = u32::reinterpret(x);
    storage_1[(o + 2i32) as usize] = u32::reinterpret(y);
    storage_1[(o + 3i32) as usize] = u32::reinterpret(z);
}

#[cube]
fn cross_rn_0(a: i32, b: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    storage_1[o as usize] = u32::reinterpret(fma(
        f32::reinterpret(storage_0[(a + 1i32) as usize]),
        f32::reinterpret(storage_1[(b + 2i32) as usize]),
        (-(f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_1[(b + 1i32) as usize]))),
    ));
    storage_1[(o + 1i32) as usize] = u32::reinterpret(fma(
        f32::reinterpret(storage_0[(a + 2i32) as usize]),
        f32::reinterpret(storage_1[b as usize]),
        (-(f32::reinterpret(storage_0[a as usize])
            * f32::reinterpret(storage_1[(b + 2i32) as usize]))),
    ));
    storage_1[(o + 2i32) as usize] = u32::reinterpret(fma(
        f32::reinterpret(storage_0[a as usize]),
        f32::reinterpret(storage_1[(b + 1i32) as usize]),
        (-(f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_1[b as usize]))),
    ));
}

#[cube]
fn body_ipos_0(
    b: i32,
    com: i32,
    out: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(out + k) as usize] = u32::reinterpret(
                (f32::reinterpret(model[(TABLE_IPOS + ((3i32 * b) + k)) as usize])
                    + (if (b == (f32::reinterpret(model[(TABLE_MISC + 1i32) as usize]) as i32)) {
                        f32::reinterpret(storage_0[(com + k) as usize])
                    } else {
                        0f32
                    })),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn body_force_0(
    b: i32,
    Q: i32,
    W: i32,
    AL: i32,
    A: i32,
    ipos: i32,
    F: i32,
    N: i32,
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(28usize);
    let private = private_mem.as_mut_slice();
    qrot_0(Q, ipos, 0i32, storage_0, private);
    cross_0(AL, 0i32, 3i32, storage_0, private);
    cross_0(W, 0i32, 9i32, storage_0, private);
    cross_0(W, 9i32, 6i32, storage_0, private);
    let mut m = f32::reinterpret(model[(TABLE_MASS + b) as usize]);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(F + k) as usize] = u32::reinterpret(
                (m * ((f32::reinterpret(storage_0[(A + k) as usize])
                    + f32::reinterpret(private[(3i32 + k) as usize]))
                    + f32::reinterpret(private[(6i32 + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
    {
        let temp_1 = (TABLE_IQUAT + (4i32 * b));
        qmul_0(Q, temp_1, 12i32, model, storage_0, private)
    };
    qrot_inv_0(12i32, W, 16i32, private, storage_0);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(16i32 + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(16i32 + k) as usize])
                    * f32::reinterpret(model[(TABLE_INERT + ((3i32 * b) + k)) as usize])),
            );
            k = k + 1i32;
        }
    }
    qrot_2(12i32, 16i32, 19i32, private);
    qrot_inv_0(12i32, AL, 16i32, private, storage_0);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(16i32 + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(16i32 + k) as usize])
                    * f32::reinterpret(model[(TABLE_INERT + ((3i32 * b) + k)) as usize])),
            );
            k = k + 1i32;
        }
    }
    qrot_2(12i32, 16i32, 22i32, private);
    cross_0(W, 19i32, 3i32, storage_0, private);
    cross_1(0i32, F, 25i32, private, storage_0);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(N + k) as usize] = u32::reinterpret(
                ((f32::reinterpret(private[(22i32 + k) as usize])
                    + f32::reinterpret(private[(3i32 + k) as usize]))
                    + f32::reinterpret(private[(25i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn qrot_0(q: i32, v: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut tx = (2f32
        * ((f32::reinterpret(storage_0[(q + 2i32) as usize])
            * f32::reinterpret(storage_0[(v + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_0[(v + 1i32) as usize]))));
    let mut ty = (2f32
        * ((f32::reinterpret(storage_0[(q + 3i32) as usize])
            * f32::reinterpret(storage_0[v as usize]))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_0[(v + 2i32) as usize]))));
    let mut tz = (2f32
        * ((f32::reinterpret(storage_0[(q + 1i32) as usize])
            * f32::reinterpret(storage_0[(v + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_0[v as usize]))));
    storage_1[o as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_0[v as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tx))
            + (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tz))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize]) * ty)),
    );
    storage_1[(o + 1i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_0[(v + 1i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * ty))
            + (f32::reinterpret(storage_0[(q + 3i32) as usize]) * tx))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize]) * tz)),
    );
    storage_1[(o + 2i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_0[(v + 2i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tz))
            + (f32::reinterpret(storage_0[(q + 1i32) as usize]) * ty))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tx)),
    );
}

#[cube]
fn cross_0(a: i32, b: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    storage_1[o as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_1[(b + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 2i32) as usize])
                * f32::reinterpret(storage_1[(b + 1i32) as usize]))),
    );
    storage_1[(o + 1i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_1[b as usize]))
            - (f32::reinterpret(storage_0[a as usize])
                * f32::reinterpret(storage_1[(b + 2i32) as usize]))),
    );
    storage_1[(o + 2i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[a as usize])
            * f32::reinterpret(storage_1[(b + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 1i32) as usize])
                * f32::reinterpret(storage_1[b as usize]))),
    );
}

#[cube]
fn qmul_0(a: i32, b: i32, o: i32, model: &[u32], storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut w = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(model[b as usize]))
        - (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(model[(b + 1i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(model[(b + 2i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(model[(b + 3i32) as usize])));
    let mut x = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(model[(b + 1i32) as usize]))
        + (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(model[b as usize])))
        + (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(model[(b + 3i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(model[(b + 2i32) as usize])));
    let mut y = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(model[(b + 2i32) as usize]))
        - (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(model[(b + 3i32) as usize])))
        + (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(model[b as usize])))
        + (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(model[(b + 1i32) as usize])));
    let mut z = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(model[(b + 3i32) as usize]))
        + (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(model[(b + 2i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(model[(b + 1i32) as usize])))
        + (f32::reinterpret(storage_0[(a + 3i32) as usize]) * f32::reinterpret(model[b as usize])));
    storage_1[o as usize] = u32::reinterpret(w);
    storage_1[(o + 1i32) as usize] = u32::reinterpret(x);
    storage_1[(o + 2i32) as usize] = u32::reinterpret(y);
    storage_1[(o + 3i32) as usize] = u32::reinterpret(z);
}

#[cube]
fn qrot_inv_0(q: i32, v: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(4usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(f32::reinterpret(storage_0[q as usize]));
    private[1i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 1i32) as usize])));
    private[2i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 2i32) as usize])));
    private[3i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 3i32) as usize])));
    qrot_1(0i32, v, o, private, storage_1, storage_0);
}

#[cube]
fn qrot_1(
    q: i32,
    v: i32,
    o: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) {
    let mut tx = (2f32
        * ((f32::reinterpret(storage_0[(q + 2i32) as usize])
            * f32::reinterpret(storage_1[(v + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_1[(v + 1i32) as usize]))));
    let mut ty = (2f32
        * ((f32::reinterpret(storage_0[(q + 3i32) as usize])
            * f32::reinterpret(storage_1[v as usize]))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_1[(v + 2i32) as usize]))));
    let mut tz = (2f32
        * ((f32::reinterpret(storage_0[(q + 1i32) as usize])
            * f32::reinterpret(storage_1[(v + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_1[v as usize]))));
    storage_2[o as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[v as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tx))
            + (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tz))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize]) * ty)),
    );
    storage_2[(o + 1i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[(v + 1i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * ty))
            + (f32::reinterpret(storage_0[(q + 3i32) as usize]) * tx))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize]) * tz)),
    );
    storage_2[(o + 2i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[(v + 2i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tz))
            + (f32::reinterpret(storage_0[(q + 1i32) as usize]) * ty))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tx)),
    );
}

#[cube]
fn qrot_2(q: i32, v: i32, o: i32, storage_0: &mut [u32]) {
    let mut tx = (2f32
        * ((f32::reinterpret(storage_0[(q + 2i32) as usize])
            * f32::reinterpret(storage_0[(v + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_0[(v + 1i32) as usize]))));
    let mut ty = (2f32
        * ((f32::reinterpret(storage_0[(q + 3i32) as usize])
            * f32::reinterpret(storage_0[v as usize]))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_0[(v + 2i32) as usize]))));
    let mut tz = (2f32
        * ((f32::reinterpret(storage_0[(q + 1i32) as usize])
            * f32::reinterpret(storage_0[(v + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_0[v as usize]))));
    storage_0[o as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_0[v as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tx))
            + (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tz))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize]) * ty)),
    );
    storage_0[(o + 1i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_0[(v + 1i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * ty))
            + (f32::reinterpret(storage_0[(q + 3i32) as usize]) * tx))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize]) * tz)),
    );
    storage_0[(o + 2i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_0[(v + 2i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tz))
            + (f32::reinterpret(storage_0[(q + 1i32) as usize]) * ty))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tx)),
    );
}

#[cube]
fn cross_1(a: i32, b: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    storage_0[o as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_1[(b + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 2i32) as usize])
                * f32::reinterpret(storage_1[(b + 1i32) as usize]))),
    );
    storage_0[(o + 1i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_1[b as usize]))
            - (f32::reinterpret(storage_0[a as usize])
                * f32::reinterpret(storage_1[(b + 2i32) as usize]))),
    );
    storage_0[(o + 2i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[a as usize])
            * f32::reinterpret(storage_1[(b + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 1i32) as usize])
                * f32::reinterpret(storage_1[b as usize]))),
    );
}

#[cube]
fn body_inertia_0(
    b: i32,
    Q: i32,
    X: i32,
    O: i32,
    ipos: i32,
    J: i32,
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(22usize);
    let private = private_mem.as_mut_slice();
    {
        let temp_1 = (TABLE_IQUAT + (4i32 * b));
        qmul_0(Q, temp_1, 0i32, model, storage_0, private)
    };
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[19i32 as usize] = u32::reinterpret(0f32);
            private[20i32 as usize] = u32::reinterpret(0f32);
            private[21i32 as usize] = u32::reinterpret(0f32);
            private[(19i32 + k) as usize] = u32::reinterpret(1f32);
            {
                let temp_2 = (4i32 + (3i32 * k));
                qrot_2(0i32, 19i32, temp_2, private)
            };
            k = k + 1i32;
        }
    }
    let mut I = (TABLE_INERT + (3i32 * b));
    storage_0[J as usize] = u32::reinterpret(
        ((((f32::reinterpret(model[I as usize]) * f32::reinterpret(private[4i32 as usize]))
            * f32::reinterpret(private[4i32 as usize]))
            + ((f32::reinterpret(model[(I + 1i32) as usize])
                * f32::reinterpret(private[7i32 as usize]))
                * f32::reinterpret(private[7i32 as usize])))
            + ((f32::reinterpret(model[(I + 2i32) as usize])
                * f32::reinterpret(private[10i32 as usize]))
                * f32::reinterpret(private[10i32 as usize]))),
    );
    storage_0[(J + 1i32) as usize] = u32::reinterpret(
        ((((f32::reinterpret(model[I as usize]) * f32::reinterpret(private[5i32 as usize]))
            * f32::reinterpret(private[5i32 as usize]))
            + ((f32::reinterpret(model[(I + 1i32) as usize])
                * f32::reinterpret(private[8i32 as usize]))
                * f32::reinterpret(private[8i32 as usize])))
            + ((f32::reinterpret(model[(I + 2i32) as usize])
                * f32::reinterpret(private[11i32 as usize]))
                * f32::reinterpret(private[11i32 as usize]))),
    );
    storage_0[(J + 2i32) as usize] = u32::reinterpret(
        ((((f32::reinterpret(model[I as usize]) * f32::reinterpret(private[6i32 as usize]))
            * f32::reinterpret(private[6i32 as usize]))
            + ((f32::reinterpret(model[(I + 1i32) as usize])
                * f32::reinterpret(private[9i32 as usize]))
                * f32::reinterpret(private[9i32 as usize])))
            + ((f32::reinterpret(model[(I + 2i32) as usize])
                * f32::reinterpret(private[12i32 as usize]))
                * f32::reinterpret(private[12i32 as usize]))),
    );
    storage_0[(J + 3i32) as usize] = u32::reinterpret(
        ((((f32::reinterpret(model[I as usize]) * f32::reinterpret(private[4i32 as usize]))
            * f32::reinterpret(private[5i32 as usize]))
            + ((f32::reinterpret(model[(I + 1i32) as usize])
                * f32::reinterpret(private[7i32 as usize]))
                * f32::reinterpret(private[8i32 as usize])))
            + ((f32::reinterpret(model[(I + 2i32) as usize])
                * f32::reinterpret(private[10i32 as usize]))
                * f32::reinterpret(private[11i32 as usize]))),
    );
    storage_0[(J + 4i32) as usize] = u32::reinterpret(
        ((((f32::reinterpret(model[I as usize]) * f32::reinterpret(private[4i32 as usize]))
            * f32::reinterpret(private[6i32 as usize]))
            + ((f32::reinterpret(model[(I + 1i32) as usize])
                * f32::reinterpret(private[7i32 as usize]))
                * f32::reinterpret(private[9i32 as usize])))
            + ((f32::reinterpret(model[(I + 2i32) as usize])
                * f32::reinterpret(private[10i32 as usize]))
                * f32::reinterpret(private[12i32 as usize]))),
    );
    storage_0[(J + 5i32) as usize] = u32::reinterpret(
        ((((f32::reinterpret(model[I as usize]) * f32::reinterpret(private[5i32 as usize]))
            * f32::reinterpret(private[6i32 as usize]))
            + ((f32::reinterpret(model[(I + 1i32) as usize])
                * f32::reinterpret(private[8i32 as usize]))
                * f32::reinterpret(private[9i32 as usize])))
            + ((f32::reinterpret(model[(I + 2i32) as usize])
                * f32::reinterpret(private[11i32 as usize]))
                * f32::reinterpret(private[12i32 as usize]))),
    );
    qrot_0(Q, ipos, 16i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(13i32 + k) as usize] = u32::reinterpret(
                ((f32::reinterpret(storage_0[(X + k) as usize])
                    + f32::reinterpret(private[(16i32 + k) as usize]))
                    - f32::reinterpret(storage_0[(O + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    let mut m = f32::reinterpret(model[(TABLE_MASS + b) as usize]);
    let mut cc = dot3_0(13i32, 13i32, private);
    storage_0[J as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[J as usize])
            + (m * (cc
                - (f32::reinterpret(private[13i32 as usize])
                    * f32::reinterpret(private[13i32 as usize]))))),
    );
    storage_0[(J + 1i32) as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(J + 1i32) as usize])
            + (m * (cc
                - (f32::reinterpret(private[14i32 as usize])
                    * f32::reinterpret(private[14i32 as usize]))))),
    );
    storage_0[(J + 2i32) as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(J + 2i32) as usize])
            + (m * (cc
                - (f32::reinterpret(private[15i32 as usize])
                    * f32::reinterpret(private[15i32 as usize]))))),
    );
    storage_0[(J + 3i32) as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(J + 3i32) as usize])
            - ((m * f32::reinterpret(private[13i32 as usize]))
                * f32::reinterpret(private[14i32 as usize]))),
    );
    storage_0[(J + 4i32) as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(J + 4i32) as usize])
            - ((m * f32::reinterpret(private[13i32 as usize]))
                * f32::reinterpret(private[15i32 as usize]))),
    );
    storage_0[(J + 5i32) as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(J + 5i32) as usize])
            - ((m * f32::reinterpret(private[14i32 as usize]))
                * f32::reinterpret(private[15i32 as usize]))),
    );
    storage_0[(J + 6i32) as usize] =
        u32::reinterpret((m * f32::reinterpret(private[13i32 as usize])));
    storage_0[(J + 7i32) as usize] =
        u32::reinterpret((m * f32::reinterpret(private[14i32 as usize])));
    storage_0[(J + 8i32) as usize] =
        u32::reinterpret((m * f32::reinterpret(private[15i32 as usize])));
    storage_0[(J + 9i32) as usize] = u32::reinterpret(m);
}

#[cube]
fn dot3_0(a: i32, b: i32, storage_0: &mut [u32]) -> f32 {
    (((f32::reinterpret(storage_0[a as usize]) * f32::reinterpret(storage_0[b as usize]))
        + (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_0[(b + 1i32) as usize])))
        + (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_0[(b + 2i32) as usize])))
}

#[cube]
fn dof_motion_0(
    k: i32,
    t: i32,
    Q: i32,
    X: i32,
    O: i32,
    w: i32,
    v: i32,
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut c_returned = false;
    if (k == 1i32) {
        private[0i32 as usize] = u32::reinterpret(0f32);
        private[1i32 as usize] = u32::reinterpret(0f32);
        private[2i32 as usize] = u32::reinterpret(0f32);
        if (t < 3i32) {
            private[t as usize] = u32::reinterpret(1f32);
            storage_0[w as usize] = u32::reinterpret({
                let temp_2 = {
                    let temp_1 = 0f32;
                    storage_0[(w + 2i32) as usize] = u32::reinterpret(temp_1);
                    temp_1
                };
                storage_0[(w + 1i32) as usize] = u32::reinterpret(temp_2);
                temp_2
            });
            storage_0[v as usize] = u32::reinterpret(f32::reinterpret(private[0i32 as usize]));
            storage_0[(v + 1i32) as usize] =
                u32::reinterpret(f32::reinterpret(private[1i32 as usize]));
            storage_0[(v + 2i32) as usize] =
                u32::reinterpret(f32::reinterpret(private[2i32 as usize]));
            c_returned = true;
        }
        if !c_returned {
            private[(t - 3i32) as usize] = u32::reinterpret(1f32);
            qrot_3(Q, 0i32, w, storage_0, private);
            storage_0[v as usize] = u32::reinterpret({
                let temp_4 = {
                    let temp_3 = 0f32;
                    storage_0[(v + 2i32) as usize] = u32::reinterpret(temp_3);
                    temp_3
                };
                storage_0[(v + 1i32) as usize] = u32::reinterpret(temp_4);
                temp_4
            });
            c_returned = true;
        }
    }
    if !c_returned {
        private[3i32 as usize] = u32::reinterpret(
            (f32::reinterpret(storage_0[O as usize]) - f32::reinterpret(storage_0[X as usize])),
        );
        private[4i32 as usize] = u32::reinterpret(
            (f32::reinterpret(storage_0[(O + 1i32) as usize])
                - f32::reinterpret(storage_0[(X + 1i32) as usize])),
        );
        private[5i32 as usize] = u32::reinterpret(
            (f32::reinterpret(storage_0[(O + 2i32) as usize])
                - f32::reinterpret(storage_0[(X + 2i32) as usize])),
        );
        {
            let temp_5 = (TABLE_AXIS + (3i32 * k));
            qrot_4(Q, temp_5, w, model, storage_0)
        };
        cross_1(w, 3i32, v, storage_0, private);
    }
}

#[cube]
fn qrot_3(q: i32, v: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut tx = (2f32
        * ((f32::reinterpret(storage_0[(q + 2i32) as usize])
            * f32::reinterpret(storage_1[(v + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_1[(v + 1i32) as usize]))));
    let mut ty = (2f32
        * ((f32::reinterpret(storage_0[(q + 3i32) as usize])
            * f32::reinterpret(storage_1[v as usize]))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_1[(v + 2i32) as usize]))));
    let mut tz = (2f32
        * ((f32::reinterpret(storage_0[(q + 1i32) as usize])
            * f32::reinterpret(storage_1[(v + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_1[v as usize]))));
    storage_0[o as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[v as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tx))
            + (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tz))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize]) * ty)),
    );
    storage_0[(o + 1i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[(v + 1i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * ty))
            + (f32::reinterpret(storage_0[(q + 3i32) as usize]) * tx))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize]) * tz)),
    );
    storage_0[(o + 2i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[(v + 2i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tz))
            + (f32::reinterpret(storage_0[(q + 1i32) as usize]) * ty))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tx)),
    );
}

#[cube]
fn qrot_4(q: i32, v: i32, o: i32, model: &[u32], storage_0: &mut [u32]) {
    let mut tx = (2f32
        * ((f32::reinterpret(storage_0[(q + 2i32) as usize])
            * f32::reinterpret(model[(v + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(model[(v + 1i32) as usize]))));
    let mut ty = (2f32
        * ((f32::reinterpret(storage_0[(q + 3i32) as usize])
            * f32::reinterpret(model[v as usize]))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(model[(v + 2i32) as usize]))));
    let mut tz = (2f32
        * ((f32::reinterpret(storage_0[(q + 1i32) as usize])
            * f32::reinterpret(model[(v + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(model[v as usize]))));
    storage_0[o as usize] = u32::reinterpret(
        (((f32::reinterpret(model[v as usize]) + (f32::reinterpret(storage_0[q as usize]) * tx))
            + (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tz))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize]) * ty)),
    );
    storage_0[(o + 1i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(model[(v + 1i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * ty))
            + (f32::reinterpret(storage_0[(q + 3i32) as usize]) * tx))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize]) * tz)),
    );
    storage_0[(o + 2i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(model[(v + 2i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tz))
            + (f32::reinterpret(storage_0[(q + 1i32) as usize]) * ty))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tx)),
    );
}

#[cube]
fn accumulate_0(Xb: i32, Xc: i32, Fc: i32, Nc: i32, F: i32, N: i32, storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[Xc as usize]) - f32::reinterpret(storage_0[Xb as usize])),
    );
    private[1i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(Xc + 1i32) as usize])
            - f32::reinterpret(storage_0[(Xb + 1i32) as usize])),
    );
    private[2i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(Xc + 2i32) as usize])
            - f32::reinterpret(storage_0[(Xb + 2i32) as usize])),
    );
    cross_1(0i32, Fc, 3i32, private, storage_0);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(F + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(F + k) as usize])
                    + f32::reinterpret(storage_0[(Fc + k) as usize])),
            );
            storage_0[(N + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(N + k) as usize])
                    + (f32::reinterpret(storage_0[(Nc + k) as usize])
                        + f32::reinterpret(private[(3i32 + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn torques_0(b: i32, Q: i32, F: i32, N: i32, qfrc: i32, model: &[u32], storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    if (b == 1i32) {
        qrot_inv_1(Q, N, 0i32, storage_0, private);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_0[(qfrc + k) as usize] =
                    u32::reinterpret(f32::reinterpret(storage_0[(F + k) as usize]));
                storage_0[(qfrc + (3i32 + k)) as usize] =
                    u32::reinterpret(f32::reinterpret(private[k as usize]));
                k = k + 1i32;
            }
        }
    } else {
        {
            let temp_1 = (TABLE_AXIS + (3i32 * b));
            qrot_5(Q, temp_1, 3i32, model, storage_0, private)
        };
        storage_0[(qfrc + (model[(TABLE_DADR + b) as usize] as i32)) as usize] =
            u32::reinterpret(dot3_1(3i32, N, private, storage_0));
    }
}

#[cube]
fn qrot_inv_1(q: i32, v: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(4usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(f32::reinterpret(storage_0[q as usize]));
    private[1i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 1i32) as usize])));
    private[2i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 2i32) as usize])));
    private[3i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 3i32) as usize])));
    qrot_1(0i32, v, o, private, storage_0, storage_1);
}

#[cube]
fn qrot_5(q: i32, v: i32, o: i32, model: &[u32], storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut tx = (2f32
        * ((f32::reinterpret(storage_0[(q + 2i32) as usize])
            * f32::reinterpret(model[(v + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(model[(v + 1i32) as usize]))));
    let mut ty = (2f32
        * ((f32::reinterpret(storage_0[(q + 3i32) as usize])
            * f32::reinterpret(model[v as usize]))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(model[(v + 2i32) as usize]))));
    let mut tz = (2f32
        * ((f32::reinterpret(storage_0[(q + 1i32) as usize])
            * f32::reinterpret(model[(v + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(model[v as usize]))));
    storage_1[o as usize] = u32::reinterpret(
        (((f32::reinterpret(model[v as usize]) + (f32::reinterpret(storage_0[q as usize]) * tx))
            + (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tz))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize]) * ty)),
    );
    storage_1[(o + 1i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(model[(v + 1i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * ty))
            + (f32::reinterpret(storage_0[(q + 3i32) as usize]) * tx))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize]) * tz)),
    );
    storage_1[(o + 2i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(model[(v + 2i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tz))
            + (f32::reinterpret(storage_0[(q + 1i32) as usize]) * ty))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tx)),
    );
}

#[cube]
fn dot3_1(a: i32, b: i32, storage_0: &mut [u32], storage_1: &mut [u32]) -> f32 {
    (((f32::reinterpret(storage_0[a as usize]) * f32::reinterpret(storage_1[b as usize]))
        + (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_1[(b + 1i32) as usize])))
        + (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_1[(b + 2i32) as usize])))
}

#[cube]
fn apply_inertia_0(J: i32, w: i32, v: i32, n: i32, f: i32, storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    {
        let temp_1 = (J + 6i32);
        cross_2(temp_1, v, 0i32, storage_0, private)
    };
    {
        let temp_2 = (J + 6i32);
        cross_2(temp_2, w, 3i32, storage_0, private)
    };
    storage_0[n as usize] = u32::reinterpret(
        ((((f32::reinterpret(storage_0[J as usize]) * f32::reinterpret(storage_0[w as usize]))
            + (f32::reinterpret(storage_0[(J + 3i32) as usize])
                * f32::reinterpret(storage_0[(w + 1i32) as usize])))
            + (f32::reinterpret(storage_0[(J + 4i32) as usize])
                * f32::reinterpret(storage_0[(w + 2i32) as usize])))
            + f32::reinterpret(private[0i32 as usize])),
    );
    storage_0[(n + 1i32) as usize] = u32::reinterpret(
        ((((f32::reinterpret(storage_0[(J + 3i32) as usize])
            * f32::reinterpret(storage_0[w as usize]))
            + (f32::reinterpret(storage_0[(J + 1i32) as usize])
                * f32::reinterpret(storage_0[(w + 1i32) as usize])))
            + (f32::reinterpret(storage_0[(J + 5i32) as usize])
                * f32::reinterpret(storage_0[(w + 2i32) as usize])))
            + f32::reinterpret(private[1i32 as usize])),
    );
    storage_0[(n + 2i32) as usize] = u32::reinterpret(
        ((((f32::reinterpret(storage_0[(J + 4i32) as usize])
            * f32::reinterpret(storage_0[w as usize]))
            + (f32::reinterpret(storage_0[(J + 5i32) as usize])
                * f32::reinterpret(storage_0[(w + 1i32) as usize])))
            + (f32::reinterpret(storage_0[(J + 2i32) as usize])
                * f32::reinterpret(storage_0[(w + 2i32) as usize])))
            + f32::reinterpret(private[2i32 as usize])),
    );
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(f + k) as usize] = u32::reinterpret(
                ((f32::reinterpret(storage_0[(J + 9i32) as usize])
                    * f32::reinterpret(storage_0[(v + k) as usize]))
                    - f32::reinterpret(private[(3i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn cross_2(a: i32, b: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    storage_1[o as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_0[(b + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 2i32) as usize])
                * f32::reinterpret(storage_0[(b + 1i32) as usize]))),
    );
    storage_1[(o + 1i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_0[b as usize]))
            - (f32::reinterpret(storage_0[a as usize])
                * f32::reinterpret(storage_0[(b + 2i32) as usize]))),
    );
    storage_1[(o + 2i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[a as usize])
            * f32::reinterpret(storage_0[(b + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 1i32) as usize])
                * f32::reinterpret(storage_0[b as usize]))),
    );
}

#[cube]
fn dof_motion_1(
    k: i32,
    t: i32,
    Q: i32,
    X: i32,
    O: i32,
    w: i32,
    v: i32,
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut c_returned = false;
    if (k == 1i32) {
        private[0i32 as usize] = u32::reinterpret(0f32);
        private[1i32 as usize] = u32::reinterpret(0f32);
        private[2i32 as usize] = u32::reinterpret(0f32);
        if (t < 3i32) {
            private[t as usize] = u32::reinterpret(1f32);
            storage_0[w as usize] = u32::reinterpret({
                let temp_2 = {
                    let temp_1 = 0f32;
                    storage_0[(w + 2i32) as usize] = u32::reinterpret(temp_1);
                    temp_1
                };
                storage_0[(w + 1i32) as usize] = u32::reinterpret(temp_2);
                temp_2
            });
            storage_0[v as usize] = u32::reinterpret(f32::reinterpret(private[0i32 as usize]));
            storage_0[(v + 1i32) as usize] =
                u32::reinterpret(f32::reinterpret(private[1i32 as usize]));
            storage_0[(v + 2i32) as usize] =
                u32::reinterpret(f32::reinterpret(private[2i32 as usize]));
            c_returned = true;
        }
        if !c_returned {
            private[(t - 3i32) as usize] = u32::reinterpret(1f32);
            qrot_6(Q, 0i32, w, storage_0, private);
            storage_0[v as usize] = u32::reinterpret({
                let temp_4 = {
                    let temp_3 = 0f32;
                    storage_0[(v + 2i32) as usize] = u32::reinterpret(temp_3);
                    temp_3
                };
                storage_0[(v + 1i32) as usize] = u32::reinterpret(temp_4);
                temp_4
            });
            c_returned = true;
        }
    }
    if !c_returned {
        private[3i32 as usize] = u32::reinterpret(
            (f32::reinterpret(storage_0[O as usize]) - f32::reinterpret(storage_0[X as usize])),
        );
        private[4i32 as usize] = u32::reinterpret(
            (f32::reinterpret(storage_0[(O + 1i32) as usize])
                - f32::reinterpret(storage_0[(X + 1i32) as usize])),
        );
        private[5i32 as usize] = u32::reinterpret(
            (f32::reinterpret(storage_0[(O + 2i32) as usize])
                - f32::reinterpret(storage_0[(X + 2i32) as usize])),
        );
        {
            let temp_5 = (TABLE_AXIS + (3i32 * k));
            qrot_7(Q, temp_5, w, model, storage_0)
        };
        cross_1(w, 3i32, v, storage_0, private);
    }
}

#[cube]
fn qrot_6(q: i32, v: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut tx = (2f32
        * ((f32::reinterpret(storage_0[(q + 2i32) as usize])
            * f32::reinterpret(storage_1[(v + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_1[(v + 1i32) as usize]))));
    let mut ty = (2f32
        * ((f32::reinterpret(storage_0[(q + 3i32) as usize])
            * f32::reinterpret(storage_1[v as usize]))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_1[(v + 2i32) as usize]))));
    let mut tz = (2f32
        * ((f32::reinterpret(storage_0[(q + 1i32) as usize])
            * f32::reinterpret(storage_1[(v + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_1[v as usize]))));
    storage_0[o as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[v as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tx))
            + (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tz))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize]) * ty)),
    );
    storage_0[(o + 1i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[(v + 1i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * ty))
            + (f32::reinterpret(storage_0[(q + 3i32) as usize]) * tx))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize]) * tz)),
    );
    storage_0[(o + 2i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[(v + 2i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tz))
            + (f32::reinterpret(storage_0[(q + 1i32) as usize]) * ty))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tx)),
    );
}

#[cube]
fn qrot_7(q: i32, v: i32, o: i32, model: &[u32], storage_0: &mut [u32]) {
    let mut tx = (2f32
        * ((f32::reinterpret(storage_0[(q + 2i32) as usize])
            * f32::reinterpret(model[(v + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(model[(v + 1i32) as usize]))));
    let mut ty = (2f32
        * ((f32::reinterpret(storage_0[(q + 3i32) as usize])
            * f32::reinterpret(model[v as usize]))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(model[(v + 2i32) as usize]))));
    let mut tz = (2f32
        * ((f32::reinterpret(storage_0[(q + 1i32) as usize])
            * f32::reinterpret(model[(v + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(model[v as usize]))));
    storage_0[o as usize] = u32::reinterpret(
        (((f32::reinterpret(model[v as usize]) + (f32::reinterpret(storage_0[q as usize]) * tx))
            + (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tz))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize]) * ty)),
    );
    storage_0[(o + 1i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(model[(v + 1i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * ty))
            + (f32::reinterpret(storage_0[(q + 3i32) as usize]) * tx))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize]) * tz)),
    );
    storage_0[(o + 2i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(model[(v + 2i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tz))
            + (f32::reinterpret(storage_0[(q + 1i32) as usize]) * ty))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tx)),
    );
}

#[cube]
fn chol_tree_factor_0(
    A: i32,
    L: i32,
    copy: i32,
    lane: i32,
    gpu_work: &mut [u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(70usize);
    let private = private_mem.as_mut_slice();
    sync_cube();
    let mut bit = (1u32 << (lane as u32));
    private[0i32 as usize] = u32::reinterpret(
        (if ((1u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((0i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[35i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(
        (if ((3u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((1i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[36i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(
        (if ((7u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((3i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[37i32 as usize] = u32::reinterpret(0f32);
    private[3i32 as usize] = u32::reinterpret(
        (if ((15u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((6i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[38i32 as usize] = u32::reinterpret(0f32);
    private[4i32 as usize] = u32::reinterpret(
        (if ((31u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((10i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[39i32 as usize] = u32::reinterpret(0f32);
    private[5i32 as usize] = u32::reinterpret(
        (if ((63u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((15i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[40i32 as usize] = u32::reinterpret(0f32);
    private[6i32 as usize] = u32::reinterpret(
        (if ((127u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((21i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[41i32 as usize] = u32::reinterpret(0f32);
    private[7i32 as usize] = u32::reinterpret(
        (if ((255u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((28i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[42i32 as usize] = u32::reinterpret(0f32);
    private[8i32 as usize] = u32::reinterpret(
        (if ((511u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((36i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[43i32 as usize] = u32::reinterpret(0f32);
    private[9i32 as usize] = u32::reinterpret(
        (if ((1023u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((45i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[44i32 as usize] = u32::reinterpret(0f32);
    private[10i32 as usize] = u32::reinterpret(
        (if ((2047u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((55i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[45i32 as usize] = u32::reinterpret(0f32);
    private[11i32 as usize] = u32::reinterpret(
        (if ((4095u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((66i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[46i32 as usize] = u32::reinterpret(0f32);
    private[12i32 as usize] = u32::reinterpret(
        (if ((4159u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((78i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[47i32 as usize] = u32::reinterpret(0f32);
    private[13i32 as usize] = u32::reinterpret(
        (if ((12351u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((91i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[48i32 as usize] = u32::reinterpret(0f32);
    private[14i32 as usize] = u32::reinterpret(
        (if ((28735u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((105i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[49i32 as usize] = u32::reinterpret(0f32);
    private[15i32 as usize] = u32::reinterpret(
        (if ((61503u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((120i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[50i32 as usize] = u32::reinterpret(0f32);
    private[16i32 as usize] = u32::reinterpret(
        (if ((127039u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((136i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[51i32 as usize] = u32::reinterpret(0f32);
    private[17i32 as usize] = u32::reinterpret(
        (if ((258111u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((153i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[52i32 as usize] = u32::reinterpret(0f32);
    private[18i32 as usize] = u32::reinterpret(
        (if ((262207u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((171i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[53i32 as usize] = u32::reinterpret(0f32);
    private[19i32 as usize] = u32::reinterpret(
        (if ((786495u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((190i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[54i32 as usize] = u32::reinterpret(0f32);
    private[20i32 as usize] = u32::reinterpret(
        (if ((1835071u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((210i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[55i32 as usize] = u32::reinterpret(0f32);
    private[21i32 as usize] = u32::reinterpret(
        (if ((3932223u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((231i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[56i32 as usize] = u32::reinterpret(0f32);
    private[22i32 as usize] = u32::reinterpret(
        (if ((8126527u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((253i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[57i32 as usize] = u32::reinterpret(0f32);
    private[23i32 as usize] = u32::reinterpret(
        (if ((16515135u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((276i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[58i32 as usize] = u32::reinterpret(0f32);
    private[24i32 as usize] = u32::reinterpret(
        (if ((33292351u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((300i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[59i32 as usize] = u32::reinterpret(0f32);
    private[25i32 as usize] = u32::reinterpret(
        (if ((66846783u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((325i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[60i32 as usize] = u32::reinterpret(0f32);
    private[26i32 as usize] = u32::reinterpret(
        (if ((133955647u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((351i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[61i32 as usize] = u32::reinterpret(0f32);
    private[27i32 as usize] = u32::reinterpret(
        (if ((268173375u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((378i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[62i32 as usize] = u32::reinterpret(0f32);
    private[28i32 as usize] = u32::reinterpret(
        (if ((270270527u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((406i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[63i32 as usize] = u32::reinterpret(0f32);
    private[29i32 as usize] = u32::reinterpret(
        (if ((807141439u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((435i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[64i32 as usize] = u32::reinterpret(0f32);
    private[30i32 as usize] = u32::reinterpret(
        (if ((1880883263u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((465i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[65i32 as usize] = u32::reinterpret(0f32);
    private[31i32 as usize] = u32::reinterpret(
        (if ((4028366911u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((496i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[66i32 as usize] = u32::reinterpret(0f32);
    private[32i32 as usize] = u32::reinterpret(
        (if ((4028366911u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((528i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[67i32 as usize] = u32::reinterpret(
        (if ((1u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((528i32 + lane) + 32i32)) as usize])
        } else {
            0f32
        }),
    );
    private[33i32 as usize] = u32::reinterpret(
        (if ((4028366911u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((561i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[68i32 as usize] = u32::reinterpret(
        (if ((3u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((561i32 + lane) + 32i32)) as usize])
        } else {
            0f32
        }),
    );
    private[34i32 as usize] = u32::reinterpret(
        (if ((4028366911u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((595i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[69i32 as usize] = u32::reinterpret(
        (if ((7u32 & bit) != 0u32) {
            f32::reinterpret(gpu_work[(A + ((595i32 + lane) + 32i32)) as usize])
        } else {
            0f32
        }),
    );
    sync_cube();
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[11i32 as usize]), (11i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((2047u32 & bit) != 0u32) {
            private[11i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[11i32 as usize]) * inv));
        }
        let mut c10 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (10i32 as u32));
        let mut c9 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (9i32 as u32));
        let mut c8 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (8i32 as u32));
        let mut c7 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (7i32 as u32));
        let mut c6 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (6i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (0i32 as u32));
        if ((2047u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[6i32 as usize] = u32::reinterpret(fma(
                (-c6),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[6i32 as usize]),
            ));
            private[7i32 as usize] = u32::reinterpret(fma(
                (-c7),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[7i32 as usize]),
            ));
            private[8i32 as usize] = u32::reinterpret(fma(
                (-c8),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[8i32 as usize]),
            ));
            private[9i32 as usize] = u32::reinterpret(fma(
                (-c9),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[9i32 as usize]),
            ));
            private[10i32 as usize] = u32::reinterpret(fma(
                (-c10),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[10i32 as usize]),
            ));
        }
        if (lane == 11i32) {
            private[11i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[17i32 as usize]), (17i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((127039u32 & bit) != 0u32) {
            private[17i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[17i32 as usize]) * inv));
        }
        let mut c16 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (16i32 as u32));
        let mut c15 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (15i32 as u32));
        let mut c14 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (14i32 as u32));
        let mut c13 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (13i32 as u32));
        let mut c12 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (12i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (0i32 as u32));
        if ((127039u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[12i32 as usize] = u32::reinterpret(fma(
                (-c12),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[12i32 as usize]),
            ));
            private[13i32 as usize] = u32::reinterpret(fma(
                (-c13),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[13i32 as usize]),
            ));
            private[14i32 as usize] = u32::reinterpret(fma(
                (-c14),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[14i32 as usize]),
            ));
            private[15i32 as usize] = u32::reinterpret(fma(
                (-c15),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[15i32 as usize]),
            ));
            private[16i32 as usize] = u32::reinterpret(fma(
                (-c16),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[16i32 as usize]),
            ));
        }
        if (lane == 17i32) {
            private[17i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[27i32 as usize]), (27i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((133955647u32 & bit) != 0u32) {
            private[27i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[27i32 as usize]) * inv));
        }
        let mut c26 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (26i32 as u32));
        let mut c25 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (25i32 as u32));
        let mut c24 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (24i32 as u32));
        let mut c23 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (23i32 as u32));
        let mut c22 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (22i32 as u32));
        let mut c21 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (0i32 as u32));
        if ((133955647u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
            private[22i32 as usize] = u32::reinterpret(fma(
                (-c22),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[22i32 as usize]),
            ));
            private[23i32 as usize] = u32::reinterpret(fma(
                (-c23),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[23i32 as usize]),
            ));
            private[24i32 as usize] = u32::reinterpret(fma(
                (-c24),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[24i32 as usize]),
            ));
            private[25i32 as usize] = u32::reinterpret(fma(
                (-c25),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[25i32 as usize]),
            ));
            private[26i32 as usize] = u32::reinterpret(fma(
                (-c26),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[26i32 as usize]),
            ));
        }
        if (lane == 27i32) {
            private[27i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[69i32 as usize]), (2i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((4028366911u32 & bit) != 0u32) {
            private[34i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[34i32 as usize]) * inv));
        }
        if ((3u32 & bit) != 0u32) {
            private[69i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[69i32 as usize]) * inv));
        }
        let mut c33 = plane_shuffle(f32::reinterpret(private[69i32 as usize]), (1i32 as u32));
        let mut c32 = plane_shuffle(f32::reinterpret(private[69i32 as usize]), (0i32 as u32));
        let mut c31 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (31i32 as u32));
        let mut c30 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (30i32 as u32));
        let mut c29 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (29i32 as u32));
        let mut c28 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (0i32 as u32));
        if ((4028366911u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
            private[29i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[29i32 as usize]),
            ));
            private[30i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[30i32 as usize]),
            ));
            private[31i32 as usize] = u32::reinterpret(fma(
                (-c31),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[31i32 as usize]),
            ));
            private[32i32 as usize] = u32::reinterpret(fma(
                (-c32),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[32i32 as usize]),
            ));
            private[33i32 as usize] = u32::reinterpret(fma(
                (-c33),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[33i32 as usize]),
            ));
        }
        if ((3u32 & bit) != 0u32) {
            private[35i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[35i32 as usize]),
            ));
            private[36i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[36i32 as usize]),
            ));
            private[37i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[37i32 as usize]),
            ));
            private[38i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[38i32 as usize]),
            ));
            private[39i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[39i32 as usize]),
            ));
            private[40i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[40i32 as usize]),
            ));
            private[53i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[53i32 as usize]),
            ));
            private[54i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[54i32 as usize]),
            ));
            private[55i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[55i32 as usize]),
            ));
            private[63i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[63i32 as usize]),
            ));
            private[64i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[64i32 as usize]),
            ));
            private[65i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[65i32 as usize]),
            ));
            private[66i32 as usize] = u32::reinterpret(fma(
                (-c31),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[66i32 as usize]),
            ));
            private[67i32 as usize] = u32::reinterpret(fma(
                (-c32),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[67i32 as usize]),
            ));
            private[68i32 as usize] = u32::reinterpret(fma(
                (-c33),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[68i32 as usize]),
            ));
        }
        if (lane == 2i32) {
            private[69i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[10i32 as usize]), (10i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((1023u32 & bit) != 0u32) {
            private[10i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[10i32 as usize]) * inv));
        }
        let mut c9 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (9i32 as u32));
        let mut c8 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (8i32 as u32));
        let mut c7 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (7i32 as u32));
        let mut c6 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (6i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (0i32 as u32));
        if ((1023u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[6i32 as usize] = u32::reinterpret(fma(
                (-c6),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[6i32 as usize]),
            ));
            private[7i32 as usize] = u32::reinterpret(fma(
                (-c7),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[7i32 as usize]),
            ));
            private[8i32 as usize] = u32::reinterpret(fma(
                (-c8),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[8i32 as usize]),
            ));
            private[9i32 as usize] = u32::reinterpret(fma(
                (-c9),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[9i32 as usize]),
            ));
        }
        if (lane == 10i32) {
            private[10i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[16i32 as usize]), (16i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((61503u32 & bit) != 0u32) {
            private[16i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[16i32 as usize]) * inv));
        }
        let mut c15 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (15i32 as u32));
        let mut c14 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (14i32 as u32));
        let mut c13 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (13i32 as u32));
        let mut c12 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (12i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (0i32 as u32));
        if ((61503u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[12i32 as usize] = u32::reinterpret(fma(
                (-c12),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[12i32 as usize]),
            ));
            private[13i32 as usize] = u32::reinterpret(fma(
                (-c13),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[13i32 as usize]),
            ));
            private[14i32 as usize] = u32::reinterpret(fma(
                (-c14),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[14i32 as usize]),
            ));
            private[15i32 as usize] = u32::reinterpret(fma(
                (-c15),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[15i32 as usize]),
            ));
        }
        if (lane == 16i32) {
            private[16i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[26i32 as usize]), (26i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((66846783u32 & bit) != 0u32) {
            private[26i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[26i32 as usize]) * inv));
        }
        let mut c25 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (25i32 as u32));
        let mut c24 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (24i32 as u32));
        let mut c23 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (23i32 as u32));
        let mut c22 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (22i32 as u32));
        let mut c21 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (0i32 as u32));
        if ((66846783u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
            private[22i32 as usize] = u32::reinterpret(fma(
                (-c22),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[22i32 as usize]),
            ));
            private[23i32 as usize] = u32::reinterpret(fma(
                (-c23),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[23i32 as usize]),
            ));
            private[24i32 as usize] = u32::reinterpret(fma(
                (-c24),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[24i32 as usize]),
            ));
            private[25i32 as usize] = u32::reinterpret(fma(
                (-c25),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[25i32 as usize]),
            ));
        }
        if (lane == 26i32) {
            private[26i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[68i32 as usize]), (1i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((4028366911u32 & bit) != 0u32) {
            private[33i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[33i32 as usize]) * inv));
        }
        if ((1u32 & bit) != 0u32) {
            private[68i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[68i32 as usize]) * inv));
        }
        let mut c32 = plane_shuffle(f32::reinterpret(private[68i32 as usize]), (0i32 as u32));
        let mut c31 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (31i32 as u32));
        let mut c30 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (30i32 as u32));
        let mut c29 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (29i32 as u32));
        let mut c28 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (0i32 as u32));
        if ((4028366911u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
            private[29i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[29i32 as usize]),
            ));
            private[30i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[30i32 as usize]),
            ));
            private[31i32 as usize] = u32::reinterpret(fma(
                (-c31),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[31i32 as usize]),
            ));
            private[32i32 as usize] = u32::reinterpret(fma(
                (-c32),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[32i32 as usize]),
            ));
        }
        if ((1u32 & bit) != 0u32) {
            private[35i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[35i32 as usize]),
            ));
            private[36i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[36i32 as usize]),
            ));
            private[37i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[37i32 as usize]),
            ));
            private[38i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[38i32 as usize]),
            ));
            private[39i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[39i32 as usize]),
            ));
            private[40i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[40i32 as usize]),
            ));
            private[53i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[53i32 as usize]),
            ));
            private[54i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[54i32 as usize]),
            ));
            private[55i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[55i32 as usize]),
            ));
            private[63i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[63i32 as usize]),
            ));
            private[64i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[64i32 as usize]),
            ));
            private[65i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[65i32 as usize]),
            ));
            private[66i32 as usize] = u32::reinterpret(fma(
                (-c31),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[66i32 as usize]),
            ));
            private[67i32 as usize] = u32::reinterpret(fma(
                (-c32),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[67i32 as usize]),
            ));
        }
        if (lane == 1i32) {
            private[68i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[9i32 as usize]), (9i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((511u32 & bit) != 0u32) {
            private[9i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[9i32 as usize]) * inv));
        }
        let mut c8 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (8i32 as u32));
        let mut c7 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (7i32 as u32));
        let mut c6 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (6i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (0i32 as u32));
        if ((511u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[6i32 as usize] = u32::reinterpret(fma(
                (-c6),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[6i32 as usize]),
            ));
            private[7i32 as usize] = u32::reinterpret(fma(
                (-c7),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[7i32 as usize]),
            ));
            private[8i32 as usize] = u32::reinterpret(fma(
                (-c8),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[8i32 as usize]),
            ));
        }
        if (lane == 9i32) {
            private[9i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[15i32 as usize]), (15i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((28735u32 & bit) != 0u32) {
            private[15i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[15i32 as usize]) * inv));
        }
        let mut c14 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (14i32 as u32));
        let mut c13 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (13i32 as u32));
        let mut c12 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (12i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (0i32 as u32));
        if ((28735u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[12i32 as usize] = u32::reinterpret(fma(
                (-c12),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[12i32 as usize]),
            ));
            private[13i32 as usize] = u32::reinterpret(fma(
                (-c13),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[13i32 as usize]),
            ));
            private[14i32 as usize] = u32::reinterpret(fma(
                (-c14),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[14i32 as usize]),
            ));
        }
        if (lane == 15i32) {
            private[15i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[25i32 as usize]), (25i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((33292351u32 & bit) != 0u32) {
            private[25i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[25i32 as usize]) * inv));
        }
        let mut c24 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (24i32 as u32));
        let mut c23 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (23i32 as u32));
        let mut c22 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (22i32 as u32));
        let mut c21 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (0i32 as u32));
        if ((33292351u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
            private[22i32 as usize] = u32::reinterpret(fma(
                (-c22),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[22i32 as usize]),
            ));
            private[23i32 as usize] = u32::reinterpret(fma(
                (-c23),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[23i32 as usize]),
            ));
            private[24i32 as usize] = u32::reinterpret(fma(
                (-c24),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[24i32 as usize]),
            ));
        }
        if (lane == 25i32) {
            private[25i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[67i32 as usize]), (0i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((4028366911u32 & bit) != 0u32) {
            private[32i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[32i32 as usize]) * inv));
        }
        let mut c31 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (31i32 as u32));
        let mut c30 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (30i32 as u32));
        let mut c29 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (29i32 as u32));
        let mut c28 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (0i32 as u32));
        if ((4028366911u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
            private[29i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[29i32 as usize]),
            ));
            private[30i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[30i32 as usize]),
            ));
            private[31i32 as usize] = u32::reinterpret(fma(
                (-c31),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[31i32 as usize]),
            ));
        }
        if (lane == 0i32) {
            private[67i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[8i32 as usize]), (8i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((255u32 & bit) != 0u32) {
            private[8i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[8i32 as usize]) * inv));
        }
        let mut c7 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (7i32 as u32));
        let mut c6 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (6i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (0i32 as u32));
        if ((255u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[6i32 as usize] = u32::reinterpret(fma(
                (-c6),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[6i32 as usize]),
            ));
            private[7i32 as usize] = u32::reinterpret(fma(
                (-c7),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[7i32 as usize]),
            ));
        }
        if (lane == 8i32) {
            private[8i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[14i32 as usize]), (14i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((12351u32 & bit) != 0u32) {
            private[14i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[14i32 as usize]) * inv));
        }
        let mut c13 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (13i32 as u32));
        let mut c12 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (12i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (0i32 as u32));
        if ((12351u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[12i32 as usize] = u32::reinterpret(fma(
                (-c12),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[12i32 as usize]),
            ));
            private[13i32 as usize] = u32::reinterpret(fma(
                (-c13),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[13i32 as usize]),
            ));
        }
        if (lane == 14i32) {
            private[14i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[24i32 as usize]), (24i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((16515135u32 & bit) != 0u32) {
            private[24i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[24i32 as usize]) * inv));
        }
        let mut c23 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (23i32 as u32));
        let mut c22 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (22i32 as u32));
        let mut c21 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (0i32 as u32));
        if ((16515135u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
            private[22i32 as usize] = u32::reinterpret(fma(
                (-c22),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[22i32 as usize]),
            ));
            private[23i32 as usize] = u32::reinterpret(fma(
                (-c23),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[23i32 as usize]),
            ));
        }
        if (lane == 24i32) {
            private[24i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[31i32 as usize]), (31i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((1880883263u32 & bit) != 0u32) {
            private[31i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[31i32 as usize]) * inv));
        }
        let mut c30 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (30i32 as u32));
        let mut c29 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (29i32 as u32));
        let mut c28 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (0i32 as u32));
        if ((1880883263u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
            private[29i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[29i32 as usize]),
            ));
            private[30i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[30i32 as usize]),
            ));
        }
        if (lane == 31i32) {
            private[31i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[7i32 as usize]), (7i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((127u32 & bit) != 0u32) {
            private[7i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[7i32 as usize]) * inv));
        }
        let mut c6 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (6i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (0i32 as u32));
        if ((127u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[6i32 as usize] = u32::reinterpret(fma(
                (-c6),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[6i32 as usize]),
            ));
        }
        if (lane == 7i32) {
            private[7i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[13i32 as usize]), (13i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((4159u32 & bit) != 0u32) {
            private[13i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[13i32 as usize]) * inv));
        }
        let mut c12 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (12i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (0i32 as u32));
        if ((4159u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[12i32 as usize] = u32::reinterpret(fma(
                (-c12),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[12i32 as usize]),
            ));
        }
        if (lane == 13i32) {
            private[13i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[23i32 as usize]), (23i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((8126527u32 & bit) != 0u32) {
            private[23i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[23i32 as usize]) * inv));
        }
        let mut c22 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (22i32 as u32));
        let mut c21 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (0i32 as u32));
        if ((8126527u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
            private[22i32 as usize] = u32::reinterpret(fma(
                (-c22),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[22i32 as usize]),
            ));
        }
        if (lane == 23i32) {
            private[23i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[30i32 as usize]), (30i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((807141439u32 & bit) != 0u32) {
            private[30i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[30i32 as usize]) * inv));
        }
        let mut c29 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (29i32 as u32));
        let mut c28 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (0i32 as u32));
        if ((807141439u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
            private[29i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[29i32 as usize]),
            ));
        }
        if (lane == 30i32) {
            private[30i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[6i32 as usize]), (6i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((63u32 & bit) != 0u32) {
            private[6i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[6i32 as usize]) * inv));
        }
        let mut c5 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (0i32 as u32));
        if ((63u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
        }
        if (lane == 6i32) {
            private[6i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[12i32 as usize]), (12i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((63u32 & bit) != 0u32) {
            private[12i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[12i32 as usize]) * inv));
        }
        let mut c5 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (0i32 as u32));
        if ((63u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
        }
        if (lane == 12i32) {
            private[12i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[22i32 as usize]), (22i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((3932223u32 & bit) != 0u32) {
            private[22i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[22i32 as usize]) * inv));
        }
        let mut c21 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (0i32 as u32));
        if ((3932223u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
        }
        if (lane == 22i32) {
            private[22i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[29i32 as usize]), (29i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((270270527u32 & bit) != 0u32) {
            private[29i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[29i32 as usize]) * inv));
        }
        let mut c28 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (0i32 as u32));
        if ((270270527u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
        }
        if (lane == 29i32) {
            private[29i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[21i32 as usize]), (21i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((1835071u32 & bit) != 0u32) {
            private[21i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[21i32 as usize]) * inv));
        }
        let mut c20 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (0i32 as u32));
        if ((1835071u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
        }
        if (lane == 21i32) {
            private[21i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[28i32 as usize]), (28i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((1835071u32 & bit) != 0u32) {
            private[28i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[28i32 as usize]) * inv));
        }
        let mut c20 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (0i32 as u32));
        if ((1835071u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
        }
        if (lane == 28i32) {
            private[28i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[20i32 as usize]), (20i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((786495u32 & bit) != 0u32) {
            private[20i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[20i32 as usize]) * inv));
        }
        let mut c19 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (0i32 as u32));
        if ((786495u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
        }
        if (lane == 20i32) {
            private[20i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[19i32 as usize]), (19i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((262207u32 & bit) != 0u32) {
            private[19i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[19i32 as usize]) * inv));
        }
        let mut c18 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (0i32 as u32));
        if ((262207u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
        }
        if (lane == 19i32) {
            private[19i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[18i32 as usize]), (18i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((63u32 & bit) != 0u32) {
            private[18i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[18i32 as usize]) * inv));
        }
        let mut c5 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (0i32 as u32));
        if ((63u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
        }
        if (lane == 18i32) {
            private[18i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[5i32 as usize]), (5i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((31u32 & bit) != 0u32) {
            private[5i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[5i32 as usize]) * inv));
        }
        let mut c4 = plane_shuffle(f32::reinterpret(private[5i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[5i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[5i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[5i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[5i32 as usize]), (0i32 as u32));
        if ((31u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[5i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[5i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[5i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[5i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[5i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
        }
        if (lane == 5i32) {
            private[5i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[4i32 as usize]), (4i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((15u32 & bit) != 0u32) {
            private[4i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[4i32 as usize]) * inv));
        }
        let mut c3 = plane_shuffle(f32::reinterpret(private[4i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[4i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[4i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[4i32 as usize]), (0i32 as u32));
        if ((15u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[4i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[4i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[4i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[4i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
        }
        if (lane == 4i32) {
            private[4i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[3i32 as usize]), (3i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((7u32 & bit) != 0u32) {
            private[3i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[3i32 as usize]) * inv));
        }
        let mut c2 = plane_shuffle(f32::reinterpret(private[3i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[3i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[3i32 as usize]), (0i32 as u32));
        if ((7u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[3i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[3i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[3i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
        }
        if (lane == 3i32) {
            private[3i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[2i32 as usize]), (2i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((3u32 & bit) != 0u32) {
            private[2i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[2i32 as usize]) * inv));
        }
        let mut c1 = plane_shuffle(f32::reinterpret(private[2i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[2i32 as usize]), (0i32 as u32));
        if ((3u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[2i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[2i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
        }
        if (lane == 2i32) {
            private[2i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[1i32 as usize]), (1i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((1u32 & bit) != 0u32) {
            private[1i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[1i32 as usize]) * inv));
        }
        let mut c0 = plane_shuffle(f32::reinterpret(private[1i32 as usize]), (0i32 as u32));
        if ((1u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[1i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
        }
        if (lane == 1i32) {
            private[1i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[0i32 as usize]), (0i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if (lane == 0i32) {
            private[0i32 as usize] = u32::reinterpret(d);
        }
    }
    sync_cube();
    if ((lane + 0i32) <= 0i32) {
        storage_0[(L + ((0i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[0i32 as usize]));
    }
    if ((lane + 0i32) <= 1i32) {
        storage_0[(L + ((1i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[1i32 as usize]));
    }
    if ((lane + 0i32) <= 2i32) {
        storage_0[(L + ((3i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[2i32 as usize]));
    }
    if ((lane + 0i32) <= 3i32) {
        storage_0[(L + ((6i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[3i32 as usize]));
    }
    if ((lane + 0i32) <= 4i32) {
        storage_0[(L + ((10i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[4i32 as usize]));
    }
    if ((lane + 0i32) <= 5i32) {
        storage_0[(L + ((15i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[5i32 as usize]));
    }
    if ((lane + 0i32) <= 6i32) {
        storage_0[(L + ((21i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[6i32 as usize]));
    }
    if ((lane + 0i32) <= 7i32) {
        storage_0[(L + ((28i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[7i32 as usize]));
    }
    if ((lane + 0i32) <= 8i32) {
        storage_0[(L + ((36i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[8i32 as usize]));
    }
    if ((lane + 0i32) <= 9i32) {
        storage_0[(L + ((45i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[9i32 as usize]));
    }
    if ((lane + 0i32) <= 10i32) {
        storage_0[(L + ((55i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[10i32 as usize]));
    }
    if ((lane + 0i32) <= 11i32) {
        storage_0[(L + ((66i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[11i32 as usize]));
    }
    if ((lane + 0i32) <= 12i32) {
        storage_0[(L + ((78i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[12i32 as usize]));
    }
    if ((lane + 0i32) <= 13i32) {
        storage_0[(L + ((91i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[13i32 as usize]));
    }
    if ((lane + 0i32) <= 14i32) {
        storage_0[(L + ((105i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[14i32 as usize]));
    }
    if ((lane + 0i32) <= 15i32) {
        storage_0[(L + ((120i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[15i32 as usize]));
    }
    if ((lane + 0i32) <= 16i32) {
        storage_0[(L + ((136i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[16i32 as usize]));
    }
    if ((lane + 0i32) <= 17i32) {
        storage_0[(L + ((153i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[17i32 as usize]));
    }
    if ((lane + 0i32) <= 18i32) {
        storage_0[(L + ((171i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[18i32 as usize]));
    }
    if ((lane + 0i32) <= 19i32) {
        storage_0[(L + ((190i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[19i32 as usize]));
    }
    if ((lane + 0i32) <= 20i32) {
        storage_0[(L + ((210i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[20i32 as usize]));
    }
    if ((lane + 0i32) <= 21i32) {
        storage_0[(L + ((231i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[21i32 as usize]));
    }
    if ((lane + 0i32) <= 22i32) {
        storage_0[(L + ((253i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[22i32 as usize]));
    }
    if ((lane + 0i32) <= 23i32) {
        storage_0[(L + ((276i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[23i32 as usize]));
    }
    if ((lane + 0i32) <= 24i32) {
        storage_0[(L + ((300i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[24i32 as usize]));
    }
    if ((lane + 0i32) <= 25i32) {
        storage_0[(L + ((325i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[25i32 as usize]));
    }
    if ((lane + 0i32) <= 26i32) {
        storage_0[(L + ((351i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[26i32 as usize]));
    }
    if ((lane + 0i32) <= 27i32) {
        storage_0[(L + ((378i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[27i32 as usize]));
    }
    if ((lane + 0i32) <= 28i32) {
        storage_0[(L + ((406i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[28i32 as usize]));
    }
    if ((lane + 0i32) <= 29i32) {
        storage_0[(L + ((435i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[29i32 as usize]));
    }
    if ((lane + 0i32) <= 30i32) {
        storage_0[(L + ((465i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[30i32 as usize]));
    }
    if ((lane + 0i32) <= 31i32) {
        storage_0[(L + ((496i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[31i32 as usize]));
    }
    if ((lane + 0i32) <= 32i32) {
        storage_0[(L + ((528i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[32i32 as usize]));
    }
    if ((lane + 32i32) <= 32i32) {
        storage_0[(L + ((528i32 + lane) + 32i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[67i32 as usize]));
    }
    if ((lane + 0i32) <= 33i32) {
        storage_0[(L + ((561i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[33i32 as usize]));
    }
    if ((lane + 32i32) <= 33i32) {
        storage_0[(L + ((561i32 + lane) + 32i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[68i32 as usize]));
    }
    if ((lane + 0i32) <= 34i32) {
        storage_0[(L + ((595i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[34i32 as usize]));
    }
    if ((lane + 32i32) <= 34i32) {
        storage_0[(L + ((595i32 + lane) + 32i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[69i32 as usize]));
    }
    sync_cube();
}

#[cube]
fn chol_tree_solve_0(L: i32, b: i32, lane: i32, storage_0: &mut [u32]) {
    sync_cube();
    let mut bit = (1u32 << (lane as u32));
    let mut y0 = (if ((lane + 0i32) < 35i32) {
        f32::reinterpret(storage_0[(b + (lane + 0i32)) as usize])
    } else {
        0f32
    });
    let mut iv0 = (if ((lane + 0i32) < 35i32) {
        (1f32
            / f32::reinterpret(
                storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + (lane + 0i32)))
                    as usize],
            ))
    } else {
        0f32
    });
    let mut y1 = (if ((lane + 32i32) < 35i32) {
        f32::reinterpret(storage_0[(b + (lane + 32i32)) as usize])
    } else {
        0f32
    });
    let mut iv1 = (if ((lane + 32i32) < 35i32) {
        (1f32
            / f32::reinterpret(
                storage_0[(L
                    + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + (lane + 32i32)))
                    as usize],
            ))
    } else {
        0f32
    });
    {
        let mut z = plane_shuffle((y0 * iv0), (11i32 as u32));
        if (lane == 11i32) {
            y0 = z;
        }
        if ((2047u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((66i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (17i32 as u32));
        if (lane == 17i32) {
            y0 = z;
        }
        if ((127039u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((153i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (27i32 as u32));
        if (lane == 27i32) {
            y0 = z;
        }
        if ((133955647u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((378i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y1 * iv1), (2i32 as u32));
        if (lane == 2i32) {
            y1 = z;
        }
        if ((4028366911u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((595i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
        if ((3u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(storage_0[(L + ((595i32 + lane) + 32i32)) as usize])),
                z,
                y1,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (10i32 as u32));
        if (lane == 10i32) {
            y0 = z;
        }
        if ((1023u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((55i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (16i32 as u32));
        if (lane == 16i32) {
            y0 = z;
        }
        if ((61503u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((136i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (26i32 as u32));
        if (lane == 26i32) {
            y0 = z;
        }
        if ((66846783u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((351i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y1 * iv1), (1i32 as u32));
        if (lane == 1i32) {
            y1 = z;
        }
        if ((4028366911u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((561i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
        if ((1u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(storage_0[(L + ((561i32 + lane) + 32i32)) as usize])),
                z,
                y1,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (9i32 as u32));
        if (lane == 9i32) {
            y0 = z;
        }
        if ((511u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((45i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (15i32 as u32));
        if (lane == 15i32) {
            y0 = z;
        }
        if ((28735u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((120i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (25i32 as u32));
        if (lane == 25i32) {
            y0 = z;
        }
        if ((33292351u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((325i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y1 * iv1), (0i32 as u32));
        if (lane == 0i32) {
            y1 = z;
        }
        if ((4028366911u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((528i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (8i32 as u32));
        if (lane == 8i32) {
            y0 = z;
        }
        if ((255u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((36i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (14i32 as u32));
        if (lane == 14i32) {
            y0 = z;
        }
        if ((12351u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((105i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (24i32 as u32));
        if (lane == 24i32) {
            y0 = z;
        }
        if ((16515135u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((300i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (31i32 as u32));
        if (lane == 31i32) {
            y0 = z;
        }
        if ((1880883263u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((496i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (7i32 as u32));
        if (lane == 7i32) {
            y0 = z;
        }
        if ((127u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((28i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (13i32 as u32));
        if (lane == 13i32) {
            y0 = z;
        }
        if ((4159u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((91i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (23i32 as u32));
        if (lane == 23i32) {
            y0 = z;
        }
        if ((8126527u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((276i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (30i32 as u32));
        if (lane == 30i32) {
            y0 = z;
        }
        if ((807141439u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((465i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (6i32 as u32));
        if (lane == 6i32) {
            y0 = z;
        }
        if ((63u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((21i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (12i32 as u32));
        if (lane == 12i32) {
            y0 = z;
        }
        if ((63u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((78i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (22i32 as u32));
        if (lane == 22i32) {
            y0 = z;
        }
        if ((3932223u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((253i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (29i32 as u32));
        if (lane == 29i32) {
            y0 = z;
        }
        if ((270270527u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((435i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (21i32 as u32));
        if (lane == 21i32) {
            y0 = z;
        }
        if ((1835071u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((231i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (28i32 as u32));
        if (lane == 28i32) {
            y0 = z;
        }
        if ((1835071u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((406i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (20i32 as u32));
        if (lane == 20i32) {
            y0 = z;
        }
        if ((786495u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((210i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (19i32 as u32));
        if (lane == 19i32) {
            y0 = z;
        }
        if ((262207u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((190i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (18i32 as u32));
        if (lane == 18i32) {
            y0 = z;
        }
        if ((63u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((171i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (5i32 as u32));
        if (lane == 5i32) {
            y0 = z;
        }
        if ((31u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((15i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (4i32 as u32));
        if (lane == 4i32) {
            y0 = z;
        }
        if ((15u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((10i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (3i32 as u32));
        if (lane == 3i32) {
            y0 = z;
        }
        if ((7u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((6i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (2i32 as u32));
        if (lane == 2i32) {
            y0 = z;
        }
        if ((3u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((3i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (1i32 as u32));
        if (lane == 1i32) {
            y0 = z;
        }
        if ((1u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(storage_0[(L + ((1i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (0i32 as u32));
        if (lane == 0i32) {
            y0 = z;
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (0i32 as u32));
        if (lane == 0i32) {
            y0 = x;
        }
        if ((4294967294u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 0i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 0i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (1i32 as u32));
        if (lane == 1i32) {
            y0 = x;
        }
        if ((4294967292u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 1i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 1i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (2i32 as u32));
        if (lane == 2i32) {
            y0 = x;
        }
        if ((4294967288u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 2i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 2i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (3i32 as u32));
        if (lane == 3i32) {
            y0 = x;
        }
        if ((4294967280u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 3i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 3i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (4i32 as u32));
        if (lane == 4i32) {
            y0 = x;
        }
        if ((4294967264u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 4i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 4i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (5i32 as u32));
        if (lane == 5i32) {
            y0 = x;
        }
        if ((4294967232u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 5i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 5i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (6i32 as u32));
        if (lane == 6i32) {
            y0 = x;
        }
        if ((3968u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 6i32)) as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (12i32 as u32));
        if (lane == 12i32) {
            y0 = x;
        }
        if ((253952u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 12i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (18i32 as u32));
        if (lane == 18i32) {
            y0 = x;
        }
        if ((4294443008u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 18i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 18i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (7i32 as u32));
        if (lane == 7i32) {
            y0 = x;
        }
        if ((3840u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 7i32)) as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (13i32 as u32));
        if (lane == 13i32) {
            y0 = x;
        }
        if ((245760u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 13i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (19i32 as u32));
        if (lane == 19i32) {
            y0 = x;
        }
        if ((4293918720u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 19i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 19i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (8i32 as u32));
        if (lane == 8i32) {
            y0 = x;
        }
        if ((3584u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 8i32)) as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (14i32 as u32));
        if (lane == 14i32) {
            y0 = x;
        }
        if ((229376u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 14i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (20i32 as u32));
        if (lane == 20i32) {
            y0 = x;
        }
        if ((4292870144u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 20i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 20i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (9i32 as u32));
        if (lane == 9i32) {
            y0 = x;
        }
        if ((3072u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 9i32)) as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (15i32 as u32));
        if (lane == 15i32) {
            y0 = x;
        }
        if ((196608u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 15i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (21i32 as u32));
        if (lane == 21i32) {
            y0 = x;
        }
        if ((264241152u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 21i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (28i32 as u32));
        if (lane == 28i32) {
            y0 = x;
        }
        if ((3758096384u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 28i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 28i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (10i32 as u32));
        if (lane == 10i32) {
            y0 = x;
        }
        if ((2048u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 10i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (16i32 as u32));
        if (lane == 16i32) {
            y0 = x;
        }
        if ((131072u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 16i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (22i32 as u32));
        if (lane == 22i32) {
            y0 = x;
        }
        if ((260046848u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 22i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (29i32 as u32));
        if (lane == 29i32) {
            y0 = x;
        }
        if ((3221225472u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 29i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 29i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (11i32 as u32));
        if (lane == 11i32) {
            y0 = x;
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (17i32 as u32));
        if (lane == 17i32) {
            y0 = x;
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (23i32 as u32));
        if (lane == 23i32) {
            y0 = x;
        }
        if ((251658240u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 23i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (30i32 as u32));
        if (lane == 30i32) {
            y0 = x;
        }
        if ((2147483648u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 30i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 30i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (24i32 as u32));
        if (lane == 24i32) {
            y0 = x;
        }
        if ((234881024u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 24i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (31i32 as u32));
        if (lane == 31i32) {
            y0 = x;
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 31i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (25i32 as u32));
        if (lane == 25i32) {
            y0 = x;
        }
        if ((201326592u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 25i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y1 * iv1), (0i32 as u32));
        if (lane == 0i32) {
            y1 = x;
        }
        if ((6u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 32i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (26i32 as u32));
        if (lane == 26i32) {
            y0 = x;
        }
        if ((134217728u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 26i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y1 * iv1), (1i32 as u32));
        if (lane == 1i32) {
            y1 = x;
        }
        if ((4u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 33i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (27i32 as u32));
        if (lane == 27i32) {
            y0 = x;
        }
    }
    {
        let mut x = plane_shuffle((y1 * iv1), (2i32 as u32));
        if (lane == 2i32) {
            y1 = x;
        }
    }
    sync_cube();
    if ((lane + 0i32) < 35i32) {
        storage_0[(b + (lane + 0i32)) as usize] = u32::reinterpret(y0);
    }
    if ((lane + 32i32) < 35i32) {
        storage_0[(b + (lane + 32i32)) as usize] = u32::reinterpret(y1);
    }
    sync_cube();
}

#[cube]
fn geom_poses_0(s: i32, lane: i32, model: &[u32], storage_0: &mut [u32]) {
    {
        let mut g = lane;
        while (g < 34i32) {
            let mut b = (model[(TABLE_GBODY + g) as usize] as i32);
            {
                let temp_1 = ((s + PRE_Q) + (b * 4i32));
                let temp_2 = ((s + PRE_X) + (b * 3i32));
                let temp_3 = (((s + 403i32) + PRE_GX) + (g * 3i32));
                let temp_4 = (((s + 403i32) + PRE_GQ) + (g * 4i32));
                geom_pose_0(g, temp_1, temp_2, temp_3, temp_4, model, storage_0)
            };
            g = (g + 32i32);
        }
    }
}

#[cube]
fn geom_pose_0(g: i32, Qb: i32, Xb: i32, gx: i32, gq: i32, model: &[u32], storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    {
        let temp_1 = (TABLE_GPOS + (3i32 * g));
        qrot_rn_1(Qb, temp_1, 0i32, model, storage_0, private)
    };
    {
        let mut i = 0i32;
        while (i < 3i32) {
            storage_0[(gx + i) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(Xb + i) as usize])
                    + f32::reinterpret(private[i as usize])),
            );
            i = i + 1i32;
        }
    }
    {
        let temp_2 = (TABLE_GQUAT + (4i32 * g));
        qmul_rn_2(Qb, temp_2, gq, model, storage_0)
    };
}

#[cube]
fn qmul_rn_2(a: i32, b: i32, o: i32, model: &[u32], storage_0: &mut [u32]) {
    let mut w = fma(
        (-f32::reinterpret(storage_0[(a + 3i32) as usize])),
        f32::reinterpret(model[(b + 3i32) as usize]),
        fma(
            (-f32::reinterpret(storage_0[(a + 2i32) as usize])),
            f32::reinterpret(model[(b + 2i32) as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(model[b as usize]),
                (-(f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(model[(b + 1i32) as usize]))),
            ),
        ),
    );
    let mut x = fma(
        (-f32::reinterpret(storage_0[(a + 3i32) as usize])),
        f32::reinterpret(model[(b + 2i32) as usize]),
        fma(
            f32::reinterpret(storage_0[(a + 2i32) as usize]),
            f32::reinterpret(model[(b + 3i32) as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(model[(b + 1i32) as usize]),
                (f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(model[b as usize])),
            ),
        ),
    );
    let mut y = fma(
        f32::reinterpret(storage_0[(a + 3i32) as usize]),
        f32::reinterpret(model[(b + 1i32) as usize]),
        fma(
            f32::reinterpret(storage_0[(a + 2i32) as usize]),
            f32::reinterpret(model[b as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(model[(b + 2i32) as usize]),
                (-(f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(model[(b + 3i32) as usize]))),
            ),
        ),
    );
    let mut z = fma(
        f32::reinterpret(storage_0[(a + 3i32) as usize]),
        f32::reinterpret(model[b as usize]),
        fma(
            (-f32::reinterpret(storage_0[(a + 2i32) as usize])),
            f32::reinterpret(model[(b + 1i32) as usize]),
            fma(
                f32::reinterpret(storage_0[a as usize]),
                f32::reinterpret(model[(b + 3i32) as usize]),
                (f32::reinterpret(storage_0[(a + 1i32) as usize])
                    * f32::reinterpret(model[(b + 2i32) as usize])),
            ),
        ),
    );
    storage_0[o as usize] = u32::reinterpret(w);
    storage_0[(o + 1i32) as usize] = u32::reinterpret(x);
    storage_0[(o + 2i32) as usize] = u32::reinterpret(y);
    storage_0[(o + 3i32) as usize] = u32::reinterpret(z);
}

#[cube]
fn zaxis_rn_0(q: i32, a: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(1f32);
    qrot_rn_2(q, 0i32, a, storage_0, private, storage_1);
}

#[cube]
fn qrot_rn_2(
    q: i32,
    v: i32,
    o: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) {
    let mut tx = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 2i32) as usize]),
            f32::reinterpret(storage_1[(v + 2i32) as usize]),
            (-(f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_1[(v + 1i32) as usize]))),
        ));
    let mut ty = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 3i32) as usize]),
            f32::reinterpret(storage_1[v as usize]),
            (-(f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_1[(v + 2i32) as usize]))),
        ));
    let mut tz = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 1i32) as usize]),
            f32::reinterpret(storage_1[(v + 1i32) as usize]),
            (-(f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_1[v as usize]))),
        ));
    storage_2[o as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 3i32) as usize])),
        ty,
        fma(
            f32::reinterpret(storage_0[(q + 2i32) as usize]),
            tz,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                tx,
                f32::reinterpret(storage_1[v as usize]),
            ),
        ),
    ));
    storage_2[(o + 1i32) as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 1i32) as usize])),
        tz,
        fma(
            f32::reinterpret(storage_0[(q + 3i32) as usize]),
            tx,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                ty,
                f32::reinterpret(storage_1[(v + 1i32) as usize]),
            ),
        ),
    ));
    storage_2[(o + 2i32) as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 2i32) as usize])),
        tx,
        fma(
            f32::reinterpret(storage_0[(q + 1i32) as usize]),
            ty,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                tz,
                f32::reinterpret(storage_1[(v + 2i32) as usize]),
            ),
        ),
    ));
}

#[cube]
fn collide_pair_0(
    s: i32,
    pair: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(111usize);
    let private = private_mem.as_mut_slice();
    let mut c_returned = false;
    let mut g1 = ((model[(TABLE_PWORD + pair) as usize] & 255u32) as i32);
    let mut g2 = (((model[(TABLE_PWORD + pair) as usize] >> (8i32 as u32)) & 255u32) as i32);
    let mut t1 = (model[(TABLE_GTYPE + g1) as usize] as i32);
    let mut t2 = (model[(TABLE_GTYPE + g2) as usize] as i32);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(f32::reinterpret(
                storage_0[((((s + 403i32) + PRE_GX) + (g1 * 3i32)) + k) as usize],
            ));
            private[(7i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                storage_0[((((s + 403i32) + PRE_GX) + (g2 * 3i32)) + k) as usize],
            ));
            k = k + 1i32;
        }
    }
    {
        let mut k = 0i32;
        while (k < 4i32) {
            private[(3i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                storage_0[((((s + 403i32) + PRE_GQ) + (g1 * 4i32)) + k) as usize],
            ));
            private[(10i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                storage_0[((((s + 403i32) + PRE_GQ) + (g2 * 4i32)) + k) as usize],
            ));
            k = k + 1i32;
        }
    }
    let mut sz1 = (TABLE_GSIZE + (3i32 * g1));
    let mut sz2 = (TABLE_GSIZE + (3i32 * g2));
    if (t1 == 0i32) {
        zaxis_rn_1(3i32, 14i32, private);
        private[17i32 as usize] = u32::reinterpret(
            (f32::reinterpret(private[7i32 as usize]) - f32::reinterpret(private[0i32 as usize])),
        );
        private[18i32 as usize] = u32::reinterpret(
            (f32::reinterpret(private[8i32 as usize]) - f32::reinterpret(private[1i32 as usize])),
        );
        private[19i32 as usize] = u32::reinterpret(
            (f32::reinterpret(private[9i32 as usize]) - f32::reinterpret(private[2i32 as usize])),
        );
        if (dot3_rn_0(17i32, 14i32, private)
            > f32::reinterpret(model[(TABLE_GRBOUND + g2) as usize]))
        {
            c_returned = true;
        }
        if !c_returned {
            if (t2 == 1i32) {
                let mut dist = {
                    let temp_1 = f32::reinterpret(model[sz2 as usize]);
                    plane_point_0(0i32, 14i32, 7i32, temp_1, 20i32, private)
                };
                make_frame_0(14i32, 23i32, private);
                if (dist < 0f32) {
                    add_contact_0(
                        s, pair, 0i32, dist, 20i32, 23i32, atomics, gpu_work, model, storage_0,
                        private,
                    );
                }
            } else {
                if (t2 == 2i32) {
                    zaxis_rn_1(10i32, 32i32, private);
                    plane_capsule_frame_0(14i32, 32i32, 35i32, private);
                    {
                        let mut e = 0i32;
                        while (e < 2i32) {
                            {
                                let temp_2 = f32::reinterpret(model[(sz2 + 1i32) as usize]);
                                capsule_end_0(7i32, 32i32, temp_2, e, 44i32, private)
                            };
                            let mut dist = {
                                let temp_3 = f32::reinterpret(model[sz2 as usize]);
                                plane_point_0(0i32, 14i32, 44i32, temp_3, 47i32, private)
                            };
                            if (dist < 0f32) {
                                add_contact_0(
                                    s, pair, e, dist, 47i32, 35i32, atomics, gpu_work, model,
                                    storage_0, private,
                                );
                            }
                            e = e + 1i32;
                        }
                    }
                }
            }
            c_returned = true;
        }
    }
    if !c_returned {
        {
            private[50i32 as usize] = u32::reinterpret(
                (f32::reinterpret(private[7i32 as usize])
                    - f32::reinterpret(private[0i32 as usize])),
            );
            private[51i32 as usize] = u32::reinterpret(
                (f32::reinterpret(private[8i32 as usize])
                    - f32::reinterpret(private[1i32 as usize])),
            );
            private[52i32 as usize] = u32::reinterpret(
                (f32::reinterpret(private[9i32 as usize])
                    - f32::reinterpret(private[2i32 as usize])),
            );
            let mut rb = (f32::reinterpret(model[(TABLE_GRBOUND + g1) as usize])
                + f32::reinterpret(model[(TABLE_GRBOUND + g2) as usize]));
            if (dot3_rn_0(50i32, 50i32, private) > (rb * rb)) {
                c_returned = true;
            }
        }
        if !c_returned {
            if (if (t1 == 1i32) { (t2 == 1i32) } else { false }) {
                let mut nu = {
                    let temp_4 = f32::reinterpret(model[sz1 as usize]);
                    let temp_5 = f32::reinterpret(model[sz2 as usize]);
                    sphere_sphere_0(0i32, temp_4, 7i32, temp_5, 53i32, 54i32, 57i32, private)
                };
                if (f32::reinterpret(private[53i32 as usize]) < 0f32) {
                    {
                        let temp_6 = f32::reinterpret(private[53i32 as usize]);
                        add_sphere_contact_0(
                            s, pair, 0i32, nu, temp_6, 54i32, 57i32, atomics, gpu_work, model,
                            storage_0, private,
                        )
                    };
                }
                c_returned = true;
            }
            if !c_returned {
                if (if (t1 == 1i32) { (t2 == 2i32) } else { false }) {
                    zaxis_rn_1(10i32, 60i32, private);
                    {
                        let temp_7 = f32::reinterpret(model[(sz2 + 1i32) as usize]);
                        segment_point_0(
                            0i32, 7i32, 60i32, temp_7, 63i32, 66i32, 69i32, 72i32, 73i32, 74i32,
                            private,
                        )
                    };
                    let mut nu = {
                        let temp_8 = f32::reinterpret(model[sz1 as usize]);
                        let temp_9 = f32::reinterpret(model[sz2 as usize]);
                        sphere_sphere_0(0i32, temp_8, 74i32, temp_9, 77i32, 78i32, 81i32, private)
                    };
                    if (f32::reinterpret(private[77i32 as usize]) < 0f32) {
                        {
                            let temp_10 = f32::reinterpret(private[77i32 as usize]);
                            add_sphere_contact_0(
                                s, pair, 0i32, nu, temp_10, 78i32, 81i32, atomics, gpu_work, model,
                                storage_0, private,
                            )
                        };
                    }
                    c_returned = true;
                }
                if !c_returned {
                    if (if (t1 == 2i32) { (t2 == 2i32) } else { false }) {
                        {
                            let temp_11 = f32::reinterpret(model[(sz1 + 1i32) as usize]);
                            let temp_12 = f32::reinterpret(model[(sz2 + 1i32) as usize]);
                            capcap_setup_0(
                                0i32, 3i32, temp_11, 7i32, 10i32, temp_12, 84i32, private,
                            )
                        };
                        if (f32::abs(f32::reinterpret(private[(84i32 + CAP_CAP_DET) as usize]))
                            >= 1.0e-15f32)
                        {
                            capcap_params_0(84i32, 106i32, 107i32, 109i32, 110i32, 108i32, private);
                            let mut nu = {
                                let temp_13 = f32::reinterpret(private[106i32 as usize]);
                                let temp_14 = f32::reinterpret(private[107i32 as usize]);
                                let temp_15 = f32::reinterpret(model[sz1 as usize]);
                                let temp_16 = f32::reinterpret(model[sz2 as usize]);
                                capcap_core_0(
                                    0i32, 7i32, 84i32, temp_13, temp_14, temp_15, temp_16, 99i32,
                                    100i32, 103i32, private,
                                )
                            };
                            if (f32::reinterpret(private[99i32 as usize]) < 0f32) {
                                {
                                    let temp_17 = f32::reinterpret(private[99i32 as usize]);
                                    add_sphere_contact_0(
                                        s, pair, 0i32, nu, temp_17, 100i32, 103i32, atomics,
                                        gpu_work, model, storage_0, private,
                                    )
                                };
                            }
                        } else {
                            let mut cnt = 0i32;
                            {
                                let mut e = 0i32;
                                while (if (e < 4i32) { (cnt < 2i32) } else { false }) {
                                    capcap_candidate_0(
                                        84i32, e, 106i32, 107i32, 109i32, 110i32, 108i32, private,
                                    );
                                    let mut nu = {
                                        let temp_18 = f32::reinterpret(private[106i32 as usize]);
                                        let temp_19 = f32::reinterpret(private[107i32 as usize]);
                                        let temp_20 = f32::reinterpret(model[sz1 as usize]);
                                        let temp_21 = f32::reinterpret(model[sz2 as usize]);
                                        capcap_core_0(
                                            0i32, 7i32, 84i32, temp_18, temp_19, temp_20, temp_21,
                                            99i32, 100i32, 103i32, private,
                                        )
                                    };
                                    if (f32::reinterpret(private[99i32 as usize]) <= 0f32) {
                                        cnt = cnt + 1i32;
                                        if (f32::reinterpret(private[99i32 as usize]) < 0f32) {
                                            {
                                                let temp_22 =
                                                    f32::reinterpret(private[99i32 as usize]);
                                                add_sphere_contact_0(
                                                    s, pair, e, nu, temp_22, 100i32, 103i32,
                                                    atomics, gpu_work, model, storage_0, private,
                                                )
                                            };
                                        }
                                    }
                                    e = e + 1i32;
                                }
                            }
                        }
                        c_returned = true;
                    }
                    if !c_returned {
                        atomics[1i32 as usize].fetch_or(1i32);
                    }
                }
            }
        }
    }
}

#[cube]
fn zaxis_rn_1(q: i32, a: i32, storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(1f32);
    qrot_rn_3(q, 0i32, a, storage_0, private);
}

#[cube]
fn qrot_rn_3(q: i32, v: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut tx = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 2i32) as usize]),
            f32::reinterpret(storage_1[(v + 2i32) as usize]),
            (-(f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_1[(v + 1i32) as usize]))),
        ));
    let mut ty = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 3i32) as usize]),
            f32::reinterpret(storage_1[v as usize]),
            (-(f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_1[(v + 2i32) as usize]))),
        ));
    let mut tz = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 1i32) as usize]),
            f32::reinterpret(storage_1[(v + 1i32) as usize]),
            (-(f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_1[v as usize]))),
        ));
    storage_0[o as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 3i32) as usize])),
        ty,
        fma(
            f32::reinterpret(storage_0[(q + 2i32) as usize]),
            tz,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                tx,
                f32::reinterpret(storage_1[v as usize]),
            ),
        ),
    ));
    storage_0[(o + 1i32) as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 1i32) as usize])),
        tz,
        fma(
            f32::reinterpret(storage_0[(q + 3i32) as usize]),
            tx,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                ty,
                f32::reinterpret(storage_1[(v + 1i32) as usize]),
            ),
        ),
    ));
    storage_0[(o + 2i32) as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 2i32) as usize])),
        tx,
        fma(
            f32::reinterpret(storage_0[(q + 1i32) as usize]),
            ty,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                tz,
                f32::reinterpret(storage_1[(v + 2i32) as usize]),
            ),
        ),
    ));
}

#[cube]
fn dot3_rn_0(a: i32, b: i32, storage_0: &mut [u32]) -> f32 {
    fma(
        f32::reinterpret(storage_0[(a + 2i32) as usize]),
        f32::reinterpret(storage_0[(b + 2i32) as usize]),
        fma(
            f32::reinterpret(storage_0[a as usize]),
            f32::reinterpret(storage_0[b as usize]),
            (f32::reinterpret(storage_0[(a + 1i32) as usize])
                * f32::reinterpret(storage_0[(b + 1i32) as usize])),
        ),
    )
}

#[cube]
fn plane_point_0(p1: i32, n: i32, c: i32, r: f32, pos: i32, storage_0: &mut [u32]) -> f32 {
    let mut dist = ((dot3_rn_0(c, n, storage_0) - dot3_rn_0(p1, n, storage_0)) - r);
    let mut hp = fma(0.5f32, dist, r);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(pos + k) as usize] = u32::reinterpret(fma(
                (-f32::reinterpret(storage_0[(n + k) as usize])),
                hp,
                f32::reinterpret(storage_0[(c + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    dist
}

#[cube]
fn make_frame_0(n: i32, fr: i32, storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(0f32);
    if (if ((-0.5f32) < f32::reinterpret(storage_0[(n + 1i32) as usize])) {
        (f32::reinterpret(storage_0[(n + 1i32) as usize]) < 0.5f32)
    } else {
        false
    }) {
        private[1i32 as usize] = u32::reinterpret(1f32);
    } else {
        private[2i32 as usize] = u32::reinterpret(1f32);
    }
    let mut d = dot3_rn_1(n, 0i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(fma(
                (-f32::reinterpret(storage_0[(n + k) as usize])),
                d,
                f32::reinterpret(private[k as usize]),
            ));
            k = k + 1i32;
        }
    }
    normalize3_rn_0(0i32, private);
    cross_rn_0(n, 0i32, 3i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(fr + k) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[(n + k) as usize]));
            storage_0[(fr + (3i32 + k)) as usize] =
                u32::reinterpret(f32::reinterpret(private[k as usize]));
            storage_0[(fr + (6i32 + k)) as usize] =
                u32::reinterpret(f32::reinterpret(private[(3i32 + k) as usize]));
            k = k + 1i32;
        }
    }
}

#[cube]
fn dot3_rn_1(a: i32, b: i32, storage_0: &mut [u32], storage_1: &mut [u32]) -> f32 {
    fma(
        f32::reinterpret(storage_0[(a + 2i32) as usize]),
        f32::reinterpret(storage_1[(b + 2i32) as usize]),
        fma(
            f32::reinterpret(storage_0[a as usize]),
            f32::reinterpret(storage_1[b as usize]),
            (f32::reinterpret(storage_0[(a + 1i32) as usize])
                * f32::reinterpret(storage_1[(b + 1i32) as usize])),
        ),
    )
}

#[cube]
fn normalize3_rn_0(v: i32, storage_0: &mut [u32]) {
    let mut n = f32::sqrt(dot3_rn_0(v, v, storage_0));
    if (n > 0f32) {
        storage_0[v as usize] = u32::reinterpret((f32::reinterpret(storage_0[v as usize]) / n));
        storage_0[(v + 1i32) as usize] =
            u32::reinterpret((f32::reinterpret(storage_0[(v + 1i32) as usize]) / n));
        storage_0[(v + 2i32) as usize] =
            u32::reinterpret((f32::reinterpret(storage_0[(v + 2i32) as usize]) / n));
    }
}

#[cube]
fn add_contact_0(
    s: i32,
    pair: i32,
    slot: i32,
    dist: f32,
    pos: i32,
    frame: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) -> bool {
    let mut c_returned = false;
    let mut c_result = false;
    let mut c = atomics[0i32 as usize].fetch_add(1i32);
    if (c >= 64i32) {
        c_result = false;
        c_returned = true;
    }
    if !c_returned {
        storage_0[((s + PRE_CON_PAIR) + c) as usize] = (pair) as u32;
        storage_0[((s + PRE_CON_SLOT) + c) as usize] = (slot as u8) as u32;
        storage_0[((s + PRE_CON_DIM) + c) as usize] =
            (((model[(TABLE_PWORD + pair) as usize] >> (24i32 as u32)) & 15u32) as i32) as u32;
        gpu_work[((storage_0[(s + PRE_CON_DIST) as usize] as i32) + c) as usize] =
            u32::reinterpret(dist);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                gpu_work[(((storage_0[(s + PRE_CON_POS) as usize] as i32) + (c * 3i32)) + k)
                    as usize] = u32::reinterpret(f32::reinterpret(storage_1[(pos + k) as usize]));
                k = k + 1i32;
            }
        }
        {
            let mut k = 0i32;
            while (k < 9i32) {
                gpu_work[(((storage_0[(s + PRE_CON_FRAME) as usize] as i32) + (c * 9i32)) + k)
                    as usize] = u32::reinterpret(f32::reinterpret(storage_1[(frame + k) as usize]));
                k = k + 1i32;
            }
        }
        storage_0[((s + PRE_CON_MU) + c) as usize] = u32::reinterpret(
            (if ((((model[(TABLE_PWORD + pair) as usize] >> (28i32 as u32)) & 1u32) as i32) != 0i32)
            {
                f32::reinterpret(storage_0[(s + PRE_FRIC) as usize])
            } else {
                f32::reinterpret(
                    model[(TABLE_PSET
                        + (8i32
                            * (((model[(TABLE_PWORD + pair) as usize] >> (16i32 as u32)) & 255u32)
                                as i32))) as usize],
                )
            }),
        );
        c_result = true;
        c_returned = true;
    }
    c_result
}

#[cube]
fn plane_capsule_frame_0(n: i32, axis: i32, fr: i32, storage_0: &mut [u32]) -> f32 {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut na = dot3_rn_0(n, axis, storage_0);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(fma(
                (-f32::reinterpret(storage_0[(n + k) as usize])),
                na,
                f32::reinterpret(storage_0[(axis + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    let mut bn = f32::sqrt(dot3_rn_0(0i32, 0i32, private));
    if (bn > 0f32) {
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[k as usize] =
                    u32::reinterpret((f32::reinterpret(private[k as usize]) / bn));
                k = k + 1i32;
            }
        }
    }
    if (bn < 0.5f32) {
        private[0i32 as usize] = u32::reinterpret(0f32);
        private[1i32 as usize] = u32::reinterpret(0f32);
        private[2i32 as usize] = u32::reinterpret(0f32);
        if (if ((-0.5f32) < f32::reinterpret(storage_0[(n + 1i32) as usize])) {
            (f32::reinterpret(storage_0[(n + 1i32) as usize]) < 0.5f32)
        } else {
            false
        }) {
            private[1i32 as usize] = u32::reinterpret(1f32);
        } else {
            private[2i32 as usize] = u32::reinterpret(1f32);
        }
    }
    cross_rn_0(n, 0i32, 3i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(fr + k) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[(n + k) as usize]));
            storage_0[(fr + (3i32 + k)) as usize] =
                u32::reinterpret(f32::reinterpret(private[k as usize]));
            storage_0[(fr + (6i32 + k)) as usize] =
                u32::reinterpret(f32::reinterpret(private[(3i32 + k) as usize]));
            k = k + 1i32;
        }
    }
    bn
}

#[cube]
fn capsule_end_0(p: i32, axis: i32, hl: f32, e: i32, ce: i32, storage_0: &mut [u32]) {
    {
        let mut k = 0i32;
        while (k < 3i32) {
            let mut l = (f32::reinterpret(storage_0[(axis + k) as usize]) * hl);
            storage_0[(ce + k) as usize] = u32::reinterpret(
                (if (e == 0i32) {
                    (f32::reinterpret(storage_0[(p + k) as usize]) + l)
                } else {
                    (f32::reinterpret(storage_0[(p + k) as usize]) - l)
                }),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn sphere_sphere_0(
    p1: i32,
    r1: f32,
    p2: i32,
    r2: f32,
    dist: i32,
    pos: i32,
    n: i32,
    storage_0: &mut [u32],
) -> f32 {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[p2 as usize]) - f32::reinterpret(storage_0[p1 as usize])),
    );
    private[1i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(p2 + 1i32) as usize])
            - f32::reinterpret(storage_0[(p1 + 1i32) as usize])),
    );
    private[2i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(p2 + 2i32) as usize])
            - f32::reinterpret(storage_0[(p1 + 2i32) as usize])),
    );
    let mut d = f32::sqrt(dot3_rn_0(0i32, 0i32, private));
    if (d == 0f32) {
        storage_0[n as usize] = u32::reinterpret(1f32);
        storage_0[(n + 1i32) as usize] = u32::reinterpret(0f32);
        storage_0[(n + 2i32) as usize] = u32::reinterpret(0f32);
    } else {
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_0[(n + k) as usize] =
                    u32::reinterpret((f32::reinterpret(private[k as usize]) / d));
                k = k + 1i32;
            }
        }
    }
    storage_0[dist as usize] = u32::reinterpret((d - (r1 + r2)));
    let mut hp = fma(0.5f32, f32::reinterpret(storage_0[dist as usize]), r1);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(pos + k) as usize] = u32::reinterpret(fma(
                f32::reinterpret(storage_0[(n + k) as usize]),
                hp,
                f32::reinterpret(storage_0[(p1 + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    d
}

#[cube]
fn add_sphere_contact_0(
    s: i32,
    pair: i32,
    slot: i32,
    nu: f32,
    dist: f32,
    pos: i32,
    n: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(9usize);
    let private = private_mem.as_mut_slice();
    make_frame_1(n, 0i32, storage_1, private);
    if add_contact_1(
        s, pair, slot, dist, pos, 0i32, atomics, gpu_work, model, storage_0, storage_1, private,
    ) {
        atomics[2i32 as usize].fetch_min(i32::reinterpret(nu));
    }
}

#[cube]
fn make_frame_1(n: i32, fr: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(0f32);
    if (if ((-0.5f32) < f32::reinterpret(storage_0[(n + 1i32) as usize])) {
        (f32::reinterpret(storage_0[(n + 1i32) as usize]) < 0.5f32)
    } else {
        false
    }) {
        private[1i32 as usize] = u32::reinterpret(1f32);
    } else {
        private[2i32 as usize] = u32::reinterpret(1f32);
    }
    let mut d = dot3_rn_1(n, 0i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(fma(
                (-f32::reinterpret(storage_0[(n + k) as usize])),
                d,
                f32::reinterpret(private[k as usize]),
            ));
            k = k + 1i32;
        }
    }
    normalize3_rn_0(0i32, private);
    cross_rn_0(n, 0i32, 3i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(fr + k) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[(n + k) as usize]));
            storage_1[(fr + (3i32 + k)) as usize] =
                u32::reinterpret(f32::reinterpret(private[k as usize]));
            storage_1[(fr + (6i32 + k)) as usize] =
                u32::reinterpret(f32::reinterpret(private[(3i32 + k) as usize]));
            k = k + 1i32;
        }
    }
}

#[cube]
fn add_contact_1(
    s: i32,
    pair: i32,
    slot: i32,
    dist: f32,
    pos: i32,
    frame: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) -> bool {
    let mut c_returned = false;
    let mut c_result = false;
    let mut c = atomics[0i32 as usize].fetch_add(1i32);
    if (c >= 64i32) {
        c_result = false;
        c_returned = true;
    }
    if !c_returned {
        storage_0[((s + PRE_CON_PAIR) + c) as usize] = (pair) as u32;
        storage_0[((s + PRE_CON_SLOT) + c) as usize] = (slot as u8) as u32;
        storage_0[((s + PRE_CON_DIM) + c) as usize] =
            (((model[(TABLE_PWORD + pair) as usize] >> (24i32 as u32)) & 15u32) as i32) as u32;
        gpu_work[((storage_0[(s + PRE_CON_DIST) as usize] as i32) + c) as usize] =
            u32::reinterpret(dist);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                gpu_work[(((storage_0[(s + PRE_CON_POS) as usize] as i32) + (c * 3i32)) + k)
                    as usize] = u32::reinterpret(f32::reinterpret(storage_1[(pos + k) as usize]));
                k = k + 1i32;
            }
        }
        {
            let mut k = 0i32;
            while (k < 9i32) {
                gpu_work[(((storage_0[(s + PRE_CON_FRAME) as usize] as i32) + (c * 9i32)) + k)
                    as usize] = u32::reinterpret(f32::reinterpret(storage_2[(frame + k) as usize]));
                k = k + 1i32;
            }
        }
        storage_0[((s + PRE_CON_MU) + c) as usize] = u32::reinterpret(
            (if ((((model[(TABLE_PWORD + pair) as usize] >> (28i32 as u32)) & 1u32) as i32) != 0i32)
            {
                f32::reinterpret(storage_0[(s + PRE_FRIC) as usize])
            } else {
                f32::reinterpret(
                    model[(TABLE_PSET
                        + (8i32
                            * (((model[(TABLE_PWORD + pair) as usize] >> (16i32 as u32)) & 255u32)
                                as i32))) as usize],
                )
            }),
        );
        c_result = true;
        c_returned = true;
    }
    c_result
}

#[cube]
fn segment_point_0(
    p1: i32,
    p2: i32,
    axis: i32,
    hl: f32,
    a: i32,
    ab: i32,
    ap: i32,
    gam: i32,
    t: i32,
    pt: i32,
    storage_0: &mut [u32],
) -> f32 {
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(a + k) as usize] = u32::reinterpret(fma(
                (-f32::reinterpret(storage_0[(axis + k) as usize])),
                hl,
                f32::reinterpret(storage_0[(p2 + k) as usize]),
            ));
            storage_0[(ab + k) as usize] =
                u32::reinterpret(((2f32 * f32::reinterpret(storage_0[(axis + k) as usize])) * hl));
            storage_0[(ap + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(p1 + k) as usize])
                    - f32::reinterpret(storage_0[(a + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    storage_0[gam as usize] = u32::reinterpret((dot3_rn_0(ab, ab, storage_0) + 9.99999997e-7f32));
    let mut raw = (dot3_rn_0(ap, ab, storage_0) / f32::reinterpret(storage_0[gam as usize]));
    storage_0[t as usize] = u32::reinterpret(min(max(raw, 0f32), 1f32));
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(pt + k) as usize] = u32::reinterpret(fma(
                f32::reinterpret(storage_0[t as usize]),
                f32::reinterpret(storage_0[(ab + k) as usize]),
                f32::reinterpret(storage_0[(a + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    raw
}

#[cube]
fn capcap_setup_0(
    p1: i32,
    q1: i32,
    hl1: f32,
    p2: i32,
    q2: i32,
    hl2: f32,
    c: i32,
    storage_0: &mut [u32],
) {
    {
        let temp_1 = (c + CAP_CAP_A1);
        zaxis_rn_1(q1, temp_1, storage_0)
    };
    {
        let temp_2 = (c + CAP_CAP_A2);
        zaxis_rn_1(q2, temp_2, storage_0)
    };
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[((c + CAP_CAP_A1) + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[((c + CAP_CAP_A1) + k) as usize]) * hl1),
            );
            storage_0[((c + CAP_CAP_A2) + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[((c + CAP_CAP_A2) + k) as usize]) * hl2),
            );
            storage_0[((c + CAP_CAP_DIF) + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(p1 + k) as usize])
                    - f32::reinterpret(storage_0[(p2 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    storage_0[(c + CAP_CAP_MA) as usize] = u32::reinterpret({
        let temp_3 = (c + CAP_CAP_A1);
        let temp_4 = (c + CAP_CAP_A1);
        dot3_rn_0(temp_3, temp_4, storage_0)
    });
    storage_0[(c + CAP_CAP_MB) as usize] = u32::reinterpret(
        (-{
            let temp_5 = (c + CAP_CAP_A1);
            let temp_6 = (c + CAP_CAP_A2);
            dot3_rn_0(temp_5, temp_6, storage_0)
        }),
    );
    storage_0[(c + CAP_CAP_MC) as usize] = u32::reinterpret({
        let temp_7 = (c + CAP_CAP_A2);
        let temp_8 = (c + CAP_CAP_A2);
        dot3_rn_0(temp_7, temp_8, storage_0)
    });
    storage_0[(c + CAP_CAP_U) as usize] = u32::reinterpret(
        (-{
            let temp_9 = (c + CAP_CAP_A1);
            let temp_10 = (c + CAP_CAP_DIF);
            dot3_rn_0(temp_9, temp_10, storage_0)
        }),
    );
    storage_0[(c + CAP_CAP_V) as usize] = u32::reinterpret({
        let temp_11 = (c + CAP_CAP_A2);
        let temp_12 = (c + CAP_CAP_DIF);
        dot3_rn_0(temp_11, temp_12, storage_0)
    });
    storage_0[(c + CAP_CAP_DET) as usize] = u32::reinterpret(fma(
        f32::reinterpret(storage_0[(c + CAP_CAP_MA) as usize]),
        f32::reinterpret(storage_0[(c + CAP_CAP_MC) as usize]),
        (-(f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize])
            * f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize]))),
    ));
}

#[cube]
fn capcap_params_0(c: i32, x1o: i32, x2o: i32, f1: i32, f2: i32, raw: i32, storage_0: &mut [u32]) {
    let mut x1 = (fma(
        f32::reinterpret(storage_0[(c + CAP_CAP_MC) as usize]),
        f32::reinterpret(storage_0[(c + CAP_CAP_U) as usize]),
        (-(f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize])
            * f32::reinterpret(storage_0[(c + CAP_CAP_V) as usize]))),
    ) / f32::reinterpret(storage_0[(c + CAP_CAP_DET) as usize]));
    let mut x2 = (fma(
        f32::reinterpret(storage_0[(c + CAP_CAP_MA) as usize]),
        f32::reinterpret(storage_0[(c + CAP_CAP_V) as usize]),
        (-(f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize])
            * f32::reinterpret(storage_0[(c + CAP_CAP_U) as usize]))),
    ) / f32::reinterpret(storage_0[(c + CAP_CAP_DET) as usize]));
    storage_0[f1 as usize] = ({
        let temp_1 = true;
        storage_0[f2 as usize] = (temp_1) as u32;
        temp_1
    }) as u32;
    storage_0[raw as usize] = u32::reinterpret(0f32);
    if (x1 > 1f32) {
        x1 = 1f32;
        x2 = ((f32::reinterpret(storage_0[(c + CAP_CAP_V) as usize])
            - f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize]))
            / f32::reinterpret(storage_0[(c + CAP_CAP_MC) as usize]));
        storage_0[f1 as usize] = (false) as u32;
    } else {
        if (x1 < (-1f32)) {
            x1 = (-1f32);
            x2 = ((f32::reinterpret(storage_0[(c + CAP_CAP_V) as usize])
                + f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize]))
                / f32::reinterpret(storage_0[(c + CAP_CAP_MC) as usize]));
            storage_0[f1 as usize] = (false) as u32;
        }
    }
    if (if (x2 > 1f32) { true } else { (x2 < (-1f32)) }) {
        let mut hi = (x2 > 1f32);
        x2 = (if hi { 1f32 } else { (-1f32) });
        storage_0[raw as usize] = u32::reinterpret(
            (if hi {
                ((f32::reinterpret(storage_0[(c + CAP_CAP_U) as usize])
                    - f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize]))
                    / f32::reinterpret(storage_0[(c + CAP_CAP_MA) as usize]))
            } else {
                ((f32::reinterpret(storage_0[(c + CAP_CAP_U) as usize])
                    + f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize]))
                    / f32::reinterpret(storage_0[(c + CAP_CAP_MA) as usize]))
            }),
        );
        x1 = min(
            max(f32::reinterpret(storage_0[raw as usize]), (-1f32)),
            1f32,
        );
        storage_0[f1 as usize] = (if (f32::reinterpret(storage_0[raw as usize]) >= (-1f32)) {
            (f32::reinterpret(storage_0[raw as usize]) < 1f32)
        } else {
            false
        }) as u32;
        storage_0[f2 as usize] = (false) as u32;
    }
    storage_0[x1o as usize] = u32::reinterpret(x1);
    storage_0[x2o as usize] = u32::reinterpret(x2);
}

#[cube]
fn capcap_core_0(
    p1: i32,
    p2: i32,
    c: i32,
    x1: f32,
    x2: f32,
    r1: f32,
    r2: f32,
    dist: i32,
    pos: i32,
    n: i32,
    storage_0: &mut [u32],
) -> f32 {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(fma(
                f32::reinterpret(storage_0[((c + CAP_CAP_A1) + k) as usize]),
                x1,
                f32::reinterpret(storage_0[(p1 + k) as usize]),
            ));
            private[(3i32 + k) as usize] = u32::reinterpret(fma(
                f32::reinterpret(storage_0[((c + CAP_CAP_A2) + k) as usize]),
                x2,
                f32::reinterpret(storage_0[(p2 + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    sphere_sphere_1(0i32, r1, 3i32, r2, dist, pos, n, private, storage_0)
}

#[cube]
fn sphere_sphere_1(
    p1: i32,
    r1: f32,
    p2: i32,
    r2: f32,
    dist: i32,
    pos: i32,
    n: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) -> f32 {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[p2 as usize]) - f32::reinterpret(storage_0[p1 as usize])),
    );
    private[1i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(p2 + 1i32) as usize])
            - f32::reinterpret(storage_0[(p1 + 1i32) as usize])),
    );
    private[2i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(p2 + 2i32) as usize])
            - f32::reinterpret(storage_0[(p1 + 2i32) as usize])),
    );
    let mut d = f32::sqrt(dot3_rn_0(0i32, 0i32, private));
    if (d == 0f32) {
        storage_1[n as usize] = u32::reinterpret(1f32);
        storage_1[(n + 1i32) as usize] = u32::reinterpret(0f32);
        storage_1[(n + 2i32) as usize] = u32::reinterpret(0f32);
    } else {
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_1[(n + k) as usize] =
                    u32::reinterpret((f32::reinterpret(private[k as usize]) / d));
                k = k + 1i32;
            }
        }
    }
    storage_1[dist as usize] = u32::reinterpret((d - (r1 + r2)));
    let mut hp = fma(0.5f32, f32::reinterpret(storage_1[dist as usize]), r1);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(pos + k) as usize] = u32::reinterpret(fma(
                f32::reinterpret(storage_1[(n + k) as usize]),
                hp,
                f32::reinterpret(storage_0[(p1 + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    d
}

#[cube]
fn capcap_candidate_0(
    c: i32,
    e: i32,
    x1: i32,
    x2: i32,
    f1: i32,
    f2: i32,
    raw: i32,
    storage_0: &mut [u32],
) {
    if (e < 2i32) {
        storage_0[x1 as usize] = u32::reinterpret((if (e == 0i32) { 1f32 } else { (-1f32) }));
        storage_0[raw as usize] = u32::reinterpret(
            (if (e == 0i32) {
                ((f32::reinterpret(storage_0[(c + CAP_CAP_V) as usize])
                    - f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize]))
                    / f32::reinterpret(storage_0[(c + CAP_CAP_MC) as usize]))
            } else {
                ((f32::reinterpret(storage_0[(c + CAP_CAP_V) as usize])
                    + f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize]))
                    / f32::reinterpret(storage_0[(c + CAP_CAP_MC) as usize]))
            }),
        );
        storage_0[x2 as usize] = u32::reinterpret(min(
            max(f32::reinterpret(storage_0[raw as usize]), (-1f32)),
            1f32,
        ));
        storage_0[f1 as usize] = (false) as u32;
        storage_0[f2 as usize] = (if (f32::reinterpret(storage_0[raw as usize]) >= (-1f32)) {
            (f32::reinterpret(storage_0[raw as usize]) < 1f32)
        } else {
            false
        }) as u32;
    } else {
        storage_0[x2 as usize] = u32::reinterpret((if (e == 2i32) { 1f32 } else { (-1f32) }));
        storage_0[raw as usize] = u32::reinterpret(
            (if (e == 2i32) {
                ((f32::reinterpret(storage_0[(c + CAP_CAP_U) as usize])
                    - f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize]))
                    / f32::reinterpret(storage_0[(c + CAP_CAP_MA) as usize]))
            } else {
                ((f32::reinterpret(storage_0[(c + CAP_CAP_U) as usize])
                    + f32::reinterpret(storage_0[(c + CAP_CAP_MB) as usize]))
                    / f32::reinterpret(storage_0[(c + CAP_CAP_MA) as usize]))
            }),
        );
        storage_0[x1 as usize] = u32::reinterpret(min(
            max(f32::reinterpret(storage_0[raw as usize]), (-1f32)),
            1f32,
        ));
        storage_0[f2 as usize] = (false) as u32;
        storage_0[f1 as usize] = (if (f32::reinterpret(storage_0[raw as usize]) >= (-1f32)) {
            (f32::reinterpret(storage_0[raw as usize]) < 1f32)
        } else {
            false
        }) as u32;
    }
}

#[cube]
fn uniform_int_0(x: i32, bits: i32) -> i32 {
    let mut u = 0i32;
    {
        let mut b = 0i32;
        while (b < bits) {
            u = (u | ((plane_any((((x >> b) & 1i32) != 0i32)) as i32) << b));
            b = b + 1i32;
        }
    }
    u
}

#[cube]
fn cross_3(a: i32, b: i32, o: i32, storage_0: &mut [u32]) {
    storage_0[o as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_0[(b + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 2i32) as usize])
                * f32::reinterpret(storage_0[(b + 1i32) as usize]))),
    );
    storage_0[(o + 1i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_0[b as usize]))
            - (f32::reinterpret(storage_0[a as usize])
                * f32::reinterpret(storage_0[(b + 2i32) as usize]))),
    );
    storage_0[(o + 2i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[a as usize])
            * f32::reinterpret(storage_0[(b + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 1i32) as usize])
                * f32::reinterpret(storage_0[b as usize]))),
    );
}

#[cube]
fn support_mask_0(x: u32) -> u64 {
    ((((x >> (2i32 as u32)) as u64) << (6i32 as u64))
        | (if ((x & 2u32) != 0u32) { 63u64 } else { 0u64 }))
}

#[cube]
fn limit_dists_0(i: i32, q: f32, dmin: i32, dmax: i32, model: &[u32], storage_0: &mut [u32]) {
    storage_0[dmin as usize] =
        u32::reinterpret((q - f32::reinterpret(model[(TABLE_JRANGE + (2i32 * i)) as usize])));
    storage_0[dmax as usize] = u32::reinterpret(
        (f32::reinterpret(model[(TABLE_JRANGE + ((2i32 * i) + 1i32)) as usize]) - q),
    );
}

#[cube]
fn con_jv_0(
    s: i32,
    v: i32,
    lane: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(8usize);
    let private = private_mem.as_mut_slice();
    let mut ncon = min(atomics[0i32 as usize].load(), 64i32);
    {
        let mut q = lane;
        while (q < (3i32 * ncon)) {
            let mut c = (q / 3i32);
            let mut nd = (storage_0[((s + PRE_CON_ND) + c) as usize] as i32);
            let mut J = (((storage_0[(s + PRE_CON_J) as usize] as i32) + (c * 48i32))
                + ((q % 3i32) * 16i32));
            let mut dof = ((storage_0[(s + PRE_CON_DOF) as usize] as i32) + (c * 16i32));
            let mut a0 = 0f32;
            let mut a1 = 0f32;
            {
                let mut dw = {
                    let mut temp_1 = Vector::<u32, Const<4>>::new(pack_dofs(
                        gpu_work[dof as usize],
                        gpu_work[(dof + 1i32) as usize],
                        gpu_work[(dof + 2i32) as usize],
                        gpu_work[(dof + 3i32) as usize],
                    ));
                    temp_1.insert(
                        1usize,
                        pack_dofs(
                            gpu_work[(dof + 4i32) as usize],
                            gpu_work[(dof + 5i32) as usize],
                            gpu_work[(dof + 6i32) as usize],
                            gpu_work[(dof + 7i32) as usize],
                        ),
                    );
                    temp_1.insert(
                        2usize,
                        pack_dofs(
                            gpu_work[(dof + 8i32) as usize],
                            gpu_work[(dof + 9i32) as usize],
                            gpu_work[(dof + 10i32) as usize],
                            gpu_work[(dof + 11i32) as usize],
                        ),
                    );
                    temp_1.insert(
                        3usize,
                        pack_dofs(
                            gpu_work[(dof + 12i32) as usize],
                            gpu_work[(dof + 13i32) as usize],
                            gpu_work[(dof + 14i32) as usize],
                            gpu_work[(dof + 15i32) as usize],
                        ),
                    );
                    temp_1
                };
                private[0i32 as usize] = dw.extract(0usize);
                private[1i32 as usize] = dw.extract(1usize);
                private[2i32 as usize] = dw.extract(2usize);
                private[3i32 as usize] = dw.extract(3usize);
                {
                    let mut k4 = 0i32;
                    while (k4 < 16i32) {
                        let mut j4 = {
                            let mut temp_2 = Vector::<f32, Const<4>>::new(0f32);
                            temp_2.insert(1usize, 0f32);
                            temp_2.insert(2usize, 0f32);
                            temp_2.insert(3usize, 0f32);
                            temp_2
                        };
                        if (k4 < nd) {
                            j4 = {
                                let mut temp_3 = Vector::<f32, Const<4>>::new(f32::reinterpret(
                                    gpu_work[(J + k4) as usize],
                                ));
                                temp_3.insert(
                                    1usize,
                                    f32::reinterpret(gpu_work[((J + k4) + 1i32) as usize]),
                                );
                                temp_3.insert(
                                    2usize,
                                    f32::reinterpret(gpu_work[((J + k4) + 2i32) as usize]),
                                );
                                temp_3.insert(
                                    3usize,
                                    f32::reinterpret(gpu_work[((J + k4) + 3i32) as usize]),
                                );
                                temp_3
                            };
                        }
                        private[4i32 as usize] = u32::reinterpret(j4.extract(0usize));
                        private[5i32 as usize] = u32::reinterpret(j4.extract(1usize));
                        private[6i32 as usize] = u32::reinterpret(j4.extract(2usize));
                        private[7i32 as usize] = u32::reinterpret(j4.extract(3usize));
                        {
                            let mut t = 0i32;
                            while (t < 4i32) {
                                let mut k = (k4 + t);
                                if (k < nd) {
                                    a0 = (a0
                                        + (f32::reinterpret(private[(4i32 + t) as usize])
                                            * f32::reinterpret(
                                                storage_0[(v
                                                    + (((private[(k4 >> 2i32) as usize]
                                                        >> ((8i32 * t) as u32))
                                                        & 255u32)
                                                        as i32))
                                                    as usize],
                                            )));
                                }
                                if ((k + 1i32) < nd) {
                                    a1 = (a1
                                        + (f32::reinterpret(
                                            private[(4i32 + (t + 1i32)) as usize],
                                        ) * f32::reinterpret(
                                            storage_0[(v
                                                + (((private[(k4 >> 2i32) as usize]
                                                    >> (((8i32 * t) + 8i32) as u32))
                                                    & 255u32)
                                                    as i32))
                                                as usize],
                                        )));
                                }
                                t = (t + 2i32);
                            }
                        }
                        k4 = (k4 + 4i32);
                    }
                }
            }
            storage_0[((((s + 403i32) + PRE_CON_DOT) + (c * 3i32)) + (q % 3i32)) as usize] =
                u32::reinterpret((a0 + a1));
            q = (q + 32i32);
        }
    }
    sync_cube();
}

#[cube]
fn contact_invw_0(pr: i32, mu: f32, model: &[u32]) -> f32 {
    let mut iw = (f32::reinterpret(
        model[(TABLE_BINVW
            + (model
                [(TABLE_GBODY + ((model[(TABLE_PWORD + pr) as usize] & 255u32) as i32)) as usize]
                as i32)) as usize],
    ) + f32::reinterpret(
        model[(TABLE_BINVW
            + (model[(TABLE_GBODY
                + (((model[(TABLE_PWORD + pr) as usize] >> (8i32 as u32)) & 255u32) as i32))
                as usize] as i32)) as usize],
    ));
    if ((((model[(TABLE_PWORD + pr) as usize] >> (24i32 as u32)) & 15u32) as i32) == 3i32) {
        iw = ((((fma((mu * mu), iw, iw) * 2f32) * mu) * mu)
            / f32::reinterpret(model[TABLE_SOPT as usize]));
    }
    iw
}

#[cube]
fn kbimp_0(
    solref: i32,
    solimp: i32,
    pos_imp: f32,
    h: f32,
    k: i32,
    b: i32,
    imp: i32,
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut tc = max(f32::reinterpret(model[solref as usize]), (2f32 * h));
    let mut dr = f32::reinterpret(model[(solref + 1i32) as usize]);
    let mut dmin = min(
        max(f32::reinterpret(model[solimp as usize]), 9.99999974e-5f32),
        0.999899983f32,
    );
    let mut dmax = min(
        max(
            f32::reinterpret(model[(solimp + 1i32) as usize]),
            9.99999974e-5f32,
        ),
        0.999899983f32,
    );
    let mut width = max(
        1.0e-15f32,
        f32::reinterpret(model[(solimp + 2i32) as usize]),
    );
    let mut mid = min(
        max(
            f32::reinterpret(model[(solimp + 3i32) as usize]),
            9.99999974e-5f32,
        ),
        0.999899983f32,
    );
    let mut power = 2f32;
    storage_0[k as usize] =
        u32::reinterpret((1f32 / max(1.0e-15f32, (((((dmax * dmax) * tc) * tc) * dr) * dr))));
    storage_0[b as usize] = u32::reinterpret((2f32 / max(1.0e-15f32, (dmax * tc))));
    let mut x = (f32::abs(pos_imp) / width);
    if (if (dmin == dmax) {
        true
    } else {
        (f32::reinterpret(model[(solimp + 2i32) as usize]) <= 1.0e-15f32)
    }) {
        storage_0[imp as usize] = u32::reinterpret((0.5f32 * (dmin + dmax)));
    } else {
        if (x <= 0f32) {
            storage_0[imp as usize] = u32::reinterpret(dmin);
        } else {
            if (x >= 1f32) {
                storage_0[imp as usize] = u32::reinterpret(dmax);
            } else {
                if (power == 1f32) {
                    storage_0[imp as usize] = u32::reinterpret(fma(x, (dmax - dmin), dmin));
                } else {
                    storage_0[imp as usize] = u32::reinterpret(min(
                        max(
                            {
                                let temp_1 = (x <= mid);
                                imp_raw_0(x, dmin, dmax, mid, power, temp_1)
                            },
                            dmin,
                        ),
                        dmax,
                    ));
                }
            }
        }
    }
}

#[cube]
fn imp_raw_0(x: f32, dmin: f32, dmax: f32, mid: f32, p: f32, lo: bool) -> f32 {
    (if lo {
        fma(
            (pow_imp_0(x, p) / {
                let temp_1 = (p - 1f32);
                pow_imp_0(mid, temp_1)
            }),
            (dmax - dmin),
            dmin,
        )
    } else {
        fma(
            (1f32
                - ({
                    let temp_2 = (1f32 - x);
                    pow_imp_0(temp_2, p)
                } / {
                    let temp_3 = (1f32 - mid);
                    let temp_4 = (p - 1f32);
                    pow_imp_0(temp_3, temp_4)
                })),
            (dmax - dmin),
            dmin,
        )
    })
}

#[cube]
fn pow_imp_0(x: f32, p: f32) -> f32 {
    (if (p == 2f32) {
        (x * x)
    } else {
        (if (p == 1f32) { x } else { f32::powf(x, p) })
    })
}

#[cube]
fn efc_D_0(iw: f32, imp: f32) -> f32 {
    (1f32 / max(((iw * (1f32 - imp)) / imp), 1.0e-15f32))
}

#[cube(launch)]
pub fn k_post(
    gpu_qpos: &[u32],
    gpu_qvel: &[u32],
    gpu_warm: &[u32],
    gpu_work: &mut [u32],
    gpu_oqpos: &mut [u32],
    gpu_oqvel: &mut [u32],
    gpu_owarm: &mut [u32],
    gpu_info: &mut [u32],
    gpu_tape_buf: &mut [u32],
    nw: i32,
    iterations: i32,
    k: i32,
    nsub: i32,
    has_tape: i32,
    model: &[u32],
) {
    let mut private_mem = Array::<u32>::new(2usize);
    let private = private_mem.as_mut_slice();
    let mut shared_mem = Shared::<[u32]>::new_slice(3012usize);
    let shared = shared_mem.as_mut_slice();
    let atomics_mem = Shared::<[Atomic<i32>]>::new_slice(3usize);
    let atomics = &atomics_mem;
    let mut nw = nw;
    let mut iterations = iterations;
    let mut k = k;
    let mut nsub = nsub;
    let mut tape = (if (has_tape != 0i32) { 0i32 } else { NULL });
    private[0i32 as usize] = UNIT_POS_X;
    private[1i32 as usize] = ((CUBE_POS_X * (1i32 as u32)) + (UNIT_POS_X / (32i32 as u32)));
    let mut lane = ((private[0i32 as usize] & (31i32 as u32)) as i32);
    let mut w = (private[1i32 as usize] as i32);
    if (w >= nw) {
        terminate!();
    }
    {
        let temp_1 = (((UNIT_POS_X / (32i32 as u32)) as i32) * 3012i32);
        let temp_2 = (w * 7105i32);
        post_world_on_0(
            temp_1,
            temp_2,
            w,
            lane,
            0i32,
            0i32,
            0i32,
            iterations,
            k,
            nsub,
            0i32,
            0i32,
            0i32,
            0i32,
            tape,
            atomics,
            gpu_oqpos,
            gpu_oqvel,
            gpu_work,
            model,
            shared,
            gpu_qpos,
            gpu_qvel,
            gpu_warm,
            gpu_owarm,
            gpu_info,
            gpu_tape_buf,
        )
    };
}

#[cube]
fn post_world_on_0(
    s: i32,
    g: i32,
    w: i32,
    lane: i32,
    qpos: i32,
    qvel: i32,
    warm: i32,
    iterations: i32,
    k: i32,
    nsub: i32,
    oqpos: i32,
    oqvel: i32,
    owarm: i32,
    info: i32,
    tape: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_oqpos: &mut [u32],
    gpu_oqvel: &mut [u32],
    gpu_work: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &[u32],
    storage_2: &[u32],
    storage_3: &[u32],
    storage_4: &mut [u32],
    storage_5: &mut [u32],
    storage_6: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(1usize);
    let private = private_mem.as_mut_slice();
    let mut ncon = min((gpu_work[(g + HAND_NCON) as usize] as i32), 64i32);
    let mut nefc = (gpu_work[(g + HAND_NEFC) as usize] as i32);
    let mut q = (oqpos + (w * 36i32));
    let mut v = (oqvel + (w * 35i32));
    if (k == 0i32) {
        {
            let mut i = lane;
            while (i < 36i32) {
                gpu_oqpos[(q + i) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_1[(qpos + ((w * 36i32) + i)) as usize],
                ));
                i = (i + 32i32);
            }
        }
        {
            let mut i = lane;
            while (i < 35i32) {
                gpu_oqvel[(v + i) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_2[(qvel + ((w * 35i32) + i)) as usize],
                ));
                i = (i + 32i32);
            }
        }
    }
    {
        let mut i = lane;
        while (i < 35i32) {
            storage_0[((s + POST_QACC) + i) as usize] = u32::reinterpret(f32::reinterpret(
                storage_3[(warm + ((w * 35i32) + i)) as usize],
            ));
            i = (i + 32i32);
        }
    }
    {
        let mut i = lane;
        while (i < ((35i32 * (35i32 + 1i32)) / 2i32)) {
            storage_0[((s + POST_M) + i) as usize] =
                u32::reinterpret(f32::reinterpret(gpu_work[((g + HAND_M) + i) as usize]));
            i = (i + 32i32);
        }
    }
    {
        let mut r = lane;
        while (r < nefc) {
            storage_0[((s + POST_EFC_KIND) + r) as usize] =
                (gpu_work[((g + HAND_EFC_KIND) + r) as usize] as u8) as u32;
            storage_0[((s + POST_EFC_A) + r) as usize] =
                (gpu_work[((g + HAND_EFC_A) + r) as usize] as u8) as u32;
            storage_0[((s + POST_EFC_B) + r) as usize] =
                (gpu_work[((g + HAND_EFC_B) + r) as usize] as i8) as u32;
            storage_0[((s + POST_EFC_D) + r) as usize] =
                u32::reinterpret(f32::reinterpret(gpu_work[((g + HAND_EFC_D) + r) as usize]));
            r = (r + 32i32);
        }
    }
    {
        let mut c = lane;
        while (c < ncon) {
            storage_0[((s + POST_CON_DIM) + c) as usize] =
                ((gpu_work[((g + HAND_CON_DIM) + c) as usize] as i32) as u8) as u32;
            storage_0[((s + POST_CON_ROW) + c) as usize] =
                ((gpu_work[((g + HAND_CON_ROW) + c) as usize] as i32) as u16) as u32;
            storage_0[((s + POST_CON_NROW) + c) as usize] =
                ((gpu_work[((g + HAND_CON_NROW) + c) as usize] as i32) as u8) as u32;
            storage_0[((s + POST_CON_ND) + c) as usize] =
                ((gpu_work[((g + HAND_CON_ND) + c) as usize] as i32) as u8) as u32;
            c = (c + 32i32);
        }
    }
    if (lane == 0i32) {
        atomics[0i32 as usize].store((gpu_work[(g + HAND_NCON) as usize] as i32));
        storage_0[(s + POST_NEFC) as usize] = (nefc) as u32;
        storage_0[(s + POST_NEFC_DOF) as usize] =
            (gpu_work[(g + HAND_NEFC_DOF) as usize] as i32) as u32;
        atomics[1i32 as usize].store((gpu_work[(g + HAND_UNSUPPORTED) as usize] as i32));
        atomics[2i32 as usize].store((gpu_work[(g + HAND_MIN_NU_BITS) as usize] as i32));
        storage_0[(s + POST_QPOS) as usize] = (q) as u32;
        storage_0[(s + POST_QVEL) as usize] = (v) as u32;
        storage_0[(s + POST_QSM) as usize] = (g + HAND_QSM) as u32;
        storage_0[(s + POST_QACC0) as usize] = (g + HAND_QACC0) as u32;
        storage_0[(s + POST_CON_MU) as usize] = (g + HAND_CON_MU) as u32;
        storage_0[(s + POST_EFC_AREF) as usize] = (g + HAND_EFC_AREF) as u32;
        storage_0[(s + POST_CON_PAIR) as usize] = (g + HAND_CON_PAIR) as u32;
        storage_0[(s + POST_CON_J) as usize] = (g + HAND_CON_J) as u32;
        storage_0[(s + POST_CON_DOF) as usize] = (g + HAND_CON_DOF) as u32;
        storage_0[(s + POST_CON_MASK) as usize] = (g + HAND_CON_MASK) as u32;
    }
    sync_cube();
    private[0i32 as usize] = (0i32) as u32;
    {
        let temp_1 = (if (tape != NULL) {
            (tape + (((w * nsub) + k) * 1472i32))
        } else {
            NULL
        });
        substep_post_0(
            s, iterations, lane, 0i32, temp_1, atomics, gpu_oqpos, gpu_oqvel, gpu_work, model,
            storage_0, private, storage_6,
        )
    };
    {
        let mut i = lane;
        while (i < 35i32) {
            storage_4[(owarm + ((w * 35i32) + i)) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[((s + POST_QACC) + i) as usize]));
            i = (i + 32i32);
        }
    }
    if (if (k == (nsub - 1i32)) {
        (lane == 0i32)
    } else {
        false
    }) {
        storage_5[(info + (w * 4i32)) as usize] = (private[0i32 as usize] as i32) as u32;
        storage_5[(info + ((w * 4i32) + 1i32)) as usize] = (atomics[0i32 as usize].load()) as u32;
        storage_5[(info + ((w * 4i32) + 2i32)) as usize] =
            (storage_0[(s + POST_NEFC) as usize] as i32) as u32;
        storage_5[(info + ((w * 4i32) + 3i32)) as usize] = (atomics[1i32 as usize].load()) as u32;
    }
    sync_cube();
}

#[cube]
fn substep_post_0(
    s: i32,
    iterations: i32,
    lane: i32,
    niter_out: i32,
    rec: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_oqpos: &mut [u32],
    gpu_oqvel: &mut [u32],
    gpu_work: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(28usize);
    let private = private_mem.as_mut_slice();
    let mut h = f32::reinterpret(model[TABLE_MISC as usize]);
    let mut ncon = {
        let temp_1 = min(atomics[0i32 as usize].load(), 64i32);
        uniform_int_0(temp_1, 7i32)
    };
    sync_cube();
    let mut scale =
        (1f32 / (f32::reinterpret(model[(TABLE_SOPT + 1i32) as usize]) * (35i32 as f32)));
    let mut tol = f32::reinterpret(model[(TABLE_SOPT + 2i32) as usize]);
    refresh_0(s, lane, atomics, gpu_work, storage_0);
    let mut cost = total_cost_0(s, lane, gpu_work, storage_0);
    {
        let mut i = lane;
        while (i < 35i32) {
            storage_0[(((s + 1365i32) + POST_TMP) + i) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[((s + POST_QACC) + i) as usize]));
            storage_0[((s + POST_QACC) + i) as usize] = u32::reinterpret(f32::reinterpret(
                gpu_work[((storage_0[(s + POST_QACC0) as usize] as i32) + i) as usize],
            ));
            storage_0[(((s + 1330i32) + POST_P) + i) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[((s + POST_MA) + i) as usize]));
            i = (i + 32i32);
        }
    }
    {
        let mut r = lane;
        while (r < (storage_0[(s + POST_NEFC) as usize] as i32)) {
            storage_0[(((s + 2362i32) + POST_EFC_JV) + r) as usize] = u32::reinterpret(
                f32::reinterpret(storage_0[((s + POST_EFC_JAR) + r) as usize]),
            );
            r = (r + 32i32);
        }
    }
    sync_cube();
    refresh_0(s, lane, atomics, gpu_work, storage_0);
    let mut cost0 = total_cost_0(s, lane, gpu_work, storage_0);
    if plane_all((cost0 > cost)) {
        {
            let mut i = lane;
            while (i < 35i32) {
                storage_0[((s + POST_QACC) + i) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[(((s + 1365i32) + POST_TMP) + i) as usize],
                ));
                storage_0[((s + POST_MA) + i) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[(((s + 1330i32) + POST_P) + i) as usize],
                ));
                i = (i + 32i32);
            }
        }
        {
            let mut r = lane;
            while (r < (storage_0[(s + POST_NEFC) as usize] as i32)) {
                storage_0[((s + POST_EFC_JAR) + r) as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[(((s + 2362i32) + POST_EFC_JV) + r) as usize],
                ));
                r = (r + 32i32);
            }
        }
        sync_cube();
    } else {
        cost = cost0;
    }
    sync_cube();
    newton_grad_0(s, lane, true, 0f32, atomics, gpu_work, storage_0);
    sync_cube();
    let mut world = 0u64;
    let mut grp0 = 0u32;
    let mut grp1 = 0u32;
    {
        let mut c0 = 0i32;
        while (c0 < ncon) {
            let mut c = (c0 + lane);
            let mut pr = (if (c < ncon) {
                (gpu_work[((storage_0[(s + POST_CON_PAIR) as usize] as i32) + c) as usize] as i32)
            } else {
                0i32
            });
            let mut b1 = (model
                [(TABLE_GBODY + ((model[(TABLE_PWORD + pr) as usize] & 255u32) as i32)) as usize]
                as i32);
            let mut b2 = (model[(TABLE_GBODY
                + (((model[(TABLE_PWORD + pr) as usize] >> (8i32 as u32)) & 255u32) as i32))
                as usize] as i32);
            let mut w = (if (c < ncon) {
                (if (b1 == 0i32) { true } else { (b2 == 0i32) })
            } else {
                false
            });
            world = (world | ((ballot(w) as u64) << (c0 as u64)));
            let mut g = match_any((if w { (b1 + b2) } else { ((-1i32) - lane) }));
            if (c0 == 0i32) {
                grp0 = g;
            } else {
                grp1 = g;
            }
            c0 = (c0 + 32i32);
        }
    }
    let mut it = 0i32;
    let mut conv = false;
    let mut zchanged = (if (rec != NULL) {
        (iterations <= 0i32)
    } else {
        false
    });
    let mut refact = zchanged;
    let mut zsame = false;
    while (if (it < iterations) { true } else { refact }) {
        if (if zsame { (!refact) } else { false }) {
            {
                let mut i = lane;
                while (i < 35i32) {
                    storage_0[(((s + 1330i32) + POST_P) + i) as usize] = u32::reinterpret(
                        (-f32::reinterpret(storage_0[(((s + 1330i32) + POST_GRAD) + i) as usize])),
                    );
                    i = (i + 32i32);
                }
            }
            sync_cube();
            {
                let temp_2 = (s + POST_L);
                let temp_3 = ((s + 1330i32) + POST_P);
                let temp_4 = ((s + 2362i32) + POST_CBUF);
                chol_resolve_0(temp_2, temp_3, lane, temp_4, storage_0)
            };
        } else {
            hessian_0(s, ncon, world, grp0, grp1, lane, gpu_work, model, storage_0);
            sync_cube();
            {
                let mut i = lane;
                while (i < 35i32) {
                    storage_0[(((s + 1330i32) + POST_P) + i) as usize] = u32::reinterpret(
                        (-f32::reinterpret(storage_0[(((s + 1330i32) + POST_GRAD) + i) as usize])),
                    );
                    i = (i + 32i32);
                }
            }
            sync_cube();
            {
                let temp_5 = (s + POST_L);
                let temp_6 = (s + POST_L);
                let temp_7 = ((s + 1330i32) + POST_P);
                let temp_8 = ((s + 2362i32) + POST_CBUF);
                chol_solve_bcast_0(temp_5, temp_6, temp_7, lane, temp_8, storage_0)
            };
        }
        sync_cube();
        if refact {
            break;
        }
        {
            let temp_9 = ((s + 1330i32) + POST_P);
            let temp_10 = ((s + 2362i32) + POST_EFC_JV);
            rows_jv_0(s, temp_9, temp_10, lane, atomics, gpu_work, storage_0)
        };
        {
            let temp_11 = (s + POST_M);
            let temp_12 = ((s + 1330i32) + POST_P);
            let temp_13 = ((s + 1365i32) + POST_MP);
            matvec_0(temp_11, temp_12, temp_13, lane, storage_0)
        };
        let mut a1 = 0f32;
        let mut a2 = 0f32;
        {
            let mut i = lane;
            while (i < 35i32) {
                a1 = (a1
                    + ((f32::reinterpret(storage_0[((s + POST_MA) + i) as usize])
                        - f32::reinterpret(
                            gpu_work[((storage_0[(s + POST_QSM) as usize] as i32) + i) as usize],
                        ))
                        * f32::reinterpret(storage_0[(((s + 1330i32) + POST_P) + i) as usize])));
                a2 = (a2
                    + (f32::reinterpret(storage_0[(((s + 1330i32) + POST_P) + i) as usize])
                        * f32::reinterpret(storage_0[(((s + 1365i32) + POST_MP) + i) as usize])));
                i = (i + 32i32);
            }
        }
        a1 = warp_sum_0(a1);
        a2 = warp_sum_0(a2);
        let mut RT = ((192i32 + 31i32) / 32i32);
        let mut nefc = (storage_0[(s + POST_NEFC) as usize] as i32);
        {
            let mut t = 0i32;
            while (t < RT) {
                let mut r = (lane + (32i32 * t));
                let mut v = (r < nefc);
                private[t as usize] = u32::reinterpret(
                    (if v {
                        f32::reinterpret(storage_0[((s + POST_EFC_JAR) + r) as usize])
                    } else {
                        0f32
                    }),
                );
                private[(6i32 + t) as usize] = u32::reinterpret(
                    (if v {
                        f32::reinterpret(storage_0[(((s + 2362i32) + POST_EFC_JV) + r) as usize])
                    } else {
                        0f32
                    }),
                );
                private[(12i32 + t) as usize] = u32::reinterpret(
                    (if v {
                        f32::reinterpret(storage_0[((s + POST_EFC_D) + r) as usize])
                    } else {
                        0f32
                    }),
                );
                private[(18i32 + t) as usize] = u32::reinterpret(row_floss_0(s, r, storage_0));
                t = t + 1i32;
            }
        }
        let mut alpha = 0f32;
        let mut lo = 0f32;
        let mut hi = 1.00000002e+30f32;
        let mut d0 = 0f32;
        let mut zprev = 0u32;
        let mut newton = false;
        {
            let mut k = 0i32;
            while (k <= 40i32) {
                let mut fd = 0f32;
                let mut fdd = 0f32;
                let mut z = 0u32;
                {
                    let mut t = 0i32;
                    while (t < RT) {
                        if ((32i32 * t) >= nefc) {
                            break;
                        }
                        let mut jv = f32::reinterpret(private[(6i32 + t) as usize]);
                        z = (z
                            | (({
                                let temp_14 = (lane + (32i32 * t));
                                let temp_15 =
                                    (f32::reinterpret(private[t as usize]) + (alpha * jv));
                                let temp_16 = f32::reinterpret(private[(12i32 + t) as usize]);
                                let temp_17 = f32::reinterpret(private[(18i32 + t) as usize]);
                                row_piece_0(
                                    temp_14, temp_15, temp_16, temp_17, 24i32, 25i32, private,
                                )
                            } as u32)
                                << ((2i32 * t) as u32)));
                        fd = (fd + (f32::reinterpret(private[24i32 as usize]) * jv));
                        fdd = (fdd + ((f32::reinterpret(private[25i32 as usize]) * jv) * jv));
                        t = t + 1i32;
                    }
                }
                if plane_all((if newton { (z == zprev) } else { false })) {
                    break;
                }
                if (k == 40i32) {
                    break;
                }
                fd = ((warp_sum_0(fd) + a1) + (alpha * a2));
                fdd = (warp_sum_0(fdd) + a2);
                if (k == 0i32) {
                    d0 = fd;
                    if plane_all((d0 >= 0f32)) {
                        break;
                    }
                }
                if plane_all((f32::abs(fd) <= (1.00000001e-7f32 * f32::abs(d0)))) {
                    break;
                }
                if (fd < 0f32) {
                    lo = alpha;
                } else {
                    hi = alpha;
                }
                let mut nx = (alpha - (fd / fdd));
                newton = (if (nx > lo) { (nx < hi) } else { false });
                if (!newton) {
                    nx = (if (hi < 1.00000002e+29f32) {
                        (0.5f32 * (lo + hi))
                    } else {
                        (2f32 * max(alpha, 9.99999997e-7f32))
                    });
                }
                zprev = z;
                alpha = nx;
                k = k + 1i32;
            }
        }
        let mut g = 0f32;
        {
            let mut i = lane;
            while (i < 35i32) {
                let mut qa = (f32::reinterpret(storage_0[((s + POST_QACC) + i) as usize])
                    + (alpha
                        * f32::reinterpret(storage_0[(((s + 1330i32) + POST_P) + i) as usize])));
                let mut ma = (f32::reinterpret(storage_0[((s + POST_MA) + i) as usize])
                    + (alpha
                        * f32::reinterpret(storage_0[(((s + 1365i32) + POST_MP) + i) as usize])));
                storage_0[((s + POST_QACC) + i) as usize] = u32::reinterpret(qa);
                storage_0[((s + POST_MA) + i) as usize] = u32::reinterpret(ma);
                g = (g
                    + ((0.5f32
                        * (ma
                            - f32::reinterpret(
                                gpu_work
                                    [((storage_0[(s + POST_QSM) as usize] as i32) + i) as usize],
                            )))
                        * (qa
                            - f32::reinterpret(
                                gpu_work
                                    [((storage_0[(s + POST_QACC0) as usize] as i32) + i) as usize],
                            ))));
                i = (i + 32i32);
            }
        }
        let mut chg = false;
        {
            let mut t = 0i32;
            while (t < RT) {
                let mut r = (lane + (32i32 * t));
                if ((32i32 * t) >= nefc) {
                    break;
                }
                if (r < nefc) {
                    let mut xn = (f32::reinterpret(private[t as usize])
                        + (alpha * f32::reinterpret(private[(6i32 + t) as usize])));
                    let mut z0 = {
                        let temp_18 = f32::reinterpret(private[t as usize]);
                        let temp_19 = f32::reinterpret(private[(12i32 + t) as usize]);
                        let temp_20 = f32::reinterpret(private[(18i32 + t) as usize]);
                        row_piece_0(r, temp_18, temp_19, temp_20, 26i32, 27i32, private)
                    };
                    let mut z1 = {
                        let temp_21 = f32::reinterpret(private[(12i32 + t) as usize]);
                        let temp_22 = f32::reinterpret(private[(18i32 + t) as usize]);
                        row_piece_0(r, xn, temp_21, temp_22, 26i32, 27i32, private)
                    };
                    chg = (((chg as i32) | ((z0 != z1) as i32)) != 0i32);
                    g = (g + {
                        let temp_23 = f32::reinterpret(private[(12i32 + t) as usize]);
                        let temp_24 = f32::reinterpret(private[(18i32 + t) as usize]);
                        row_cost_0(z1, xn, temp_23, temp_24)
                    });
                    storage_0[((s + POST_EFC_JAR) + r) as usize] = u32::reinterpret(xn);
                    storage_0[(((s + 2362i32) + POST_EFC_JV) + r) as usize] =
                        u32::reinterpret((-f32::reinterpret(private[26i32 as usize])));
                }
                t = t + 1i32;
            }
        }
        zsame = (!plane_any(chg));
        sync_cube();
        sync_cube();
        let mut gc = newton_grad_0(s, lane, false, g, atomics, gpu_work, storage_0);
        let mut gn = gc.extract(0usize);
        let mut newcost = gc.extract(1usize);
        let mut improvement = (scale * (cost - newcost));
        cost = newcost;
        sync_cube();
        it = it + 1i32;
        conv = plane_all(
            (if (improvement < tol) {
                true
            } else {
                ((scale * gn) < tol)
            }),
        );
        if (if conv { true } else { (it == iterations) }) {
            if (rec != NULL) {
                zchanged = plane_any(chg);
                refact = zchanged;
            }
            if (!refact) {
                break;
            }
        }
    }
    if (if (niter_out != NULL) {
        (lane == 0i32)
    } else {
        false
    }) {
        storage_1[niter_out as usize] = (it) as u32;
    }
    if (rec != NULL) {
        let mut z = zone_word_0(s, lane, storage_0);
        if (lane < ((192i32 + 31i32) / 32i32)) {
            {
                let temp_25 = f32::reinterpret(z);
                storage_2[((rec + 6i32) + lane) as usize] = u32::reinterpret(temp_25);
                temp_25
            };
        }
        {
            let temp_26 = (rec + 192i32);
            let temp_27 = (s + POST_L);
            let temp_28 = ((35i32 * (35i32 + 1i32)) / 2i32);
            let temp_29 = (832i32 - 192i32);
            tape_put_0(
                temp_26, temp_27, temp_28, temp_29, lane, storage_2, storage_0,
            )
        };
    }
    {
        let mut e = lane;
        while (e < ((35i32 * (35i32 + 1i32)) / 2i32)) {
            storage_0[((s + POST_L) + e) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[((s + POST_M) + e) as usize]));
            e = (e + 32i32);
        }
    }
    sync_cube();
    {
        let mut i = lane;
        while (i < 35i32) {
            storage_0[((s + POST_L) + (((i * (i + 1i32)) / 2i32) + i)) as usize] = u32::reinterpret(
                (f32::reinterpret(
                    storage_0[((s + POST_L) + (((i * (i + 1i32)) / 2i32) + i)) as usize],
                ) + (h * f32::reinterpret(model[(TABLE_KV + i) as usize]))),
            );
            storage_0[(((s + 1365i32) + POST_TMP) + i) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[((s + POST_MA) + i) as usize]));
            i = (i + 32i32);
        }
    }
    sync_cube();
    {
        let temp_30 = (s + POST_L);
        let temp_31 = (s + POST_L);
        chol_tree_factor_1(temp_30, temp_31, 0i32, lane, storage_0)
    };
    {
        let temp_32 = (s + POST_L);
        let temp_33 = ((s + 1365i32) + POST_TMP);
        chol_tree_solve_0(temp_32, temp_33, lane, storage_0)
    };
    if (rec != NULL) {
        {
            let temp_34 = (rec + 832i32);
            let temp_35 = (s + POST_L);
            let temp_36 = ((35i32 * (35i32 + 1i32)) / 2i32);
            let temp_37 = (1472i32 - 832i32);
            tape_put_0(
                temp_34, temp_35, temp_36, temp_37, lane, storage_2, storage_0,
            )
        };
        {
            let temp_38 = (rec + 115i32);
            let temp_39 = (s + POST_QACC);
            tape_put_0(temp_38, temp_39, 35i32, 35i32, lane, storage_2, storage_0)
        };
        {
            let temp_40 = (rec + 150i32);
            let temp_41 = ((s + 1365i32) + POST_TMP);
            let temp_42 = (192i32 - 150i32);
            tape_put_0(temp_40, temp_41, 35i32, temp_42, lane, storage_2, storage_0)
        };
        if (lane == 0i32) {
            let mut nu = f32::reinterpret(atomics[2i32 as usize].load());
            let mut fl = (((((atomics[1i32 as usize].load() & 31i32) as u32)
                | (if zchanged { 256u32 } else { 0u32 }))
                | (if conv { 0u32 } else { 512u32 }))
                | (if (nu < 0.00499999989f32) {
                    1024u32
                } else {
                    0u32
                }));
            let mut hd = ((((ncon as u32)
                | (((storage_0[(s + POST_NEFC) as usize] as i32) as u32) << (8i32 as u32)))
                | ((((storage_0[(s + POST_NEFC_DOF) as usize] as i32) - 0i32) as u32)
                    << (16i32 as u32)))
                | ((min(it, 255i32) as u32) << (24i32 as u32)));
            {
                let temp_43 = f32::reinterpret(hd);
                storage_2[rec as usize] = u32::reinterpret(temp_43);
                temp_43
            };
            {
                let temp_44 = f32::reinterpret(fl);
                storage_2[(rec + 1i32) as usize] = u32::reinterpret(temp_44);
                temp_44
            };
            {
                let temp_45 = nu;
                storage_2[(rec + 2i32) as usize] = u32::reinterpret(temp_45);
                temp_45
            };
            {
                let temp_46 = 0f32;
                storage_2[(rec + 3i32) as usize] = u32::reinterpret(temp_46);
                temp_46
            };
        }
    }
    {
        let mut i = lane;
        while (i < 35i32) {
            gpu_oqvel[((storage_0[(s + POST_QVEL) as usize] as i32) + i) as usize] =
                u32::reinterpret(
                    (f32::reinterpret(
                        gpu_oqvel[((storage_0[(s + POST_QVEL) as usize] as i32) + i) as usize],
                    ) + (h * f32::reinterpret(
                        storage_0[(((s + 1365i32) + POST_TMP) + i) as usize],
                    ))),
                );
            i = (i + 32i32);
        }
    }
    sync_cube();
    if (lane == 0i32) {
        {
            let temp_47 = (storage_0[(s + POST_QPOS) as usize] as i32);
            let temp_48 = (storage_0[(s + POST_QVEL) as usize] as i32);
            integrate_root_0(temp_47, temp_48, h, gpu_oqpos, gpu_oqvel)
        };
    }
    {
        let mut i = (6i32 + lane);
        while (i < 35i32) {
            gpu_oqpos[((storage_0[(s + POST_QPOS) as usize] as i32) + (i + 1i32)) as usize] =
                u32::reinterpret(
                    (f32::reinterpret(
                        gpu_oqpos
                            [((storage_0[(s + POST_QPOS) as usize] as i32) + (i + 1i32)) as usize],
                    ) + (h * f32::reinterpret(
                        gpu_oqvel[((storage_0[(s + POST_QVEL) as usize] as i32) + i) as usize],
                    ))),
                );
            i = (i + 32i32);
        }
    }
    sync_cube();
    sync_cube();
}

#[cube]
fn refresh_0(
    s: i32,
    lane: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    storage_0: &mut [u32],
) {
    {
        let temp_1 = (s + POST_M);
        let temp_2 = (s + POST_QACC);
        let temp_3 = (s + POST_MA);
        matvec_0(temp_1, temp_2, temp_3, lane, storage_0)
    };
    {
        let temp_4 = (s + POST_QACC);
        let temp_5 = (s + POST_EFC_JAR);
        rows_jv_0(s, temp_4, temp_5, lane, atomics, gpu_work, storage_0)
    };
    {
        let mut r = lane;
        while (r < (storage_0[(s + POST_NEFC) as usize] as i32)) {
            storage_0[((s + POST_EFC_JAR) + r) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[((s + POST_EFC_JAR) + r) as usize])
                    - f32::reinterpret(
                        gpu_work[((storage_0[(s + POST_EFC_AREF) as usize] as i32) + r) as usize],
                    )),
            );
            r = (r + 32i32);
        }
    }
    sync_cube();
}

#[cube]
fn matvec_0(A: i32, v: i32, out: i32, lane: i32, storage_0: &mut [u32]) {
    {
        let mut i = lane;
        while (i < 35i32) {
            let mut ri = (((i * (i + 1i32)) / 2i32) + 0i32);
            let mut acc = 0f32;
            let mut acc2 = 0f32;
            {
                let mut j = 0i32;
                while (j < 35i32) {
                    let mut e = (A
                        + (if (j <= i) {
                            (ri + j)
                        } else {
                            ((((j * (j + 1i32)) / 2i32) + 0i32) + i)
                        }));
                    if ((j & 1i32) != 0i32) {
                        acc2 = (acc2
                            + (f32::reinterpret(storage_0[e as usize])
                                * f32::reinterpret(storage_0[(v + j) as usize])));
                    } else {
                        acc = (acc
                            + (f32::reinterpret(storage_0[e as usize])
                                * f32::reinterpret(storage_0[(v + j) as usize])));
                    }
                    j = j + 1i32;
                }
            }
            storage_0[(out + i) as usize] = u32::reinterpret((acc + acc2));
            i = (i + 32i32);
        }
    }
    sync_cube();
}

#[cube]
fn rows_jv_0(
    s: i32,
    v: i32,
    out: i32,
    lane: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    storage_0: &mut [u32],
) {
    con_jv_1(s, v, lane, atomics, gpu_work, storage_0);
    {
        let mut r = lane;
        while (r < (storage_0[(s + POST_NEFC) as usize] as i32)) {
            let mut kind = ((storage_0[((s + POST_EFC_KIND) + r) as usize] as u8) as i32);
            let mut a = ((storage_0[((s + POST_EFC_A) + r) as usize] as u8) as i32);
            let mut b = ((storage_0[((s + POST_EFC_B) + r) as usize] as i8) as i32);
            let mut val = 0f32;
            if (kind == 0i32) {
                val = f32::reinterpret(storage_0[(v + a) as usize]);
            } else {
                if (kind == 1i32) {
                    val = ((b as f32) * f32::reinterpret(storage_0[(v + a) as usize]));
                } else {
                    if (kind == 2i32) {
                        let mut mu = f32::reinterpret(
                            gpu_work[((storage_0[(s + POST_CON_MU) as usize] as i32) + a) as usize],
                        );
                        let mut sg = (if ((b & 1i32) != 0i32) { (-1f32) } else { 1f32 });
                        val = (f32::reinterpret(
                            storage_0[(((s + 2362i32) + POST_CON_DOT) + (a * 3i32)) as usize],
                        ) + ((sg * mu)
                            * f32::reinterpret(
                                storage_0[((((s + 2362i32) + POST_CON_DOT) + (a * 3i32))
                                    + (1i32 + (b >> 1i32)))
                                    as usize],
                            )));
                    } else {
                        val = f32::reinterpret(
                            storage_0[(((s + 2362i32) + POST_CON_DOT) + (a * 3i32)) as usize],
                        );
                    }
                }
            }
            storage_0[(out + r) as usize] = u32::reinterpret(val);
            r = (r + 32i32);
        }
    }
    sync_cube();
}

#[cube]
fn con_jv_1(
    s: i32,
    v: i32,
    lane: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(8usize);
    let private = private_mem.as_mut_slice();
    let mut ncon = min(atomics[0i32 as usize].load(), 64i32);
    {
        let mut q = lane;
        while (q < (3i32 * ncon)) {
            let mut c = (q / 3i32);
            let mut nd = ((storage_0[((s + POST_CON_ND) + c) as usize] as u8) as i32);
            let mut J = (((storage_0[(s + POST_CON_J) as usize] as i32) + (c * 48i32))
                + ((q % 3i32) * 16i32));
            let mut dof = ((storage_0[(s + POST_CON_DOF) as usize] as i32) + (c * 16i32));
            let mut a0 = 0f32;
            let mut a1 = 0f32;
            {
                let mut dw = {
                    let mut temp_1 = Vector::<u32, Const<4>>::new(pack_dofs(
                        gpu_work[dof as usize],
                        gpu_work[(dof + 1i32) as usize],
                        gpu_work[(dof + 2i32) as usize],
                        gpu_work[(dof + 3i32) as usize],
                    ));
                    temp_1.insert(
                        1usize,
                        pack_dofs(
                            gpu_work[(dof + 4i32) as usize],
                            gpu_work[(dof + 5i32) as usize],
                            gpu_work[(dof + 6i32) as usize],
                            gpu_work[(dof + 7i32) as usize],
                        ),
                    );
                    temp_1.insert(
                        2usize,
                        pack_dofs(
                            gpu_work[(dof + 8i32) as usize],
                            gpu_work[(dof + 9i32) as usize],
                            gpu_work[(dof + 10i32) as usize],
                            gpu_work[(dof + 11i32) as usize],
                        ),
                    );
                    temp_1.insert(
                        3usize,
                        pack_dofs(
                            gpu_work[(dof + 12i32) as usize],
                            gpu_work[(dof + 13i32) as usize],
                            gpu_work[(dof + 14i32) as usize],
                            gpu_work[(dof + 15i32) as usize],
                        ),
                    );
                    temp_1
                };
                private[0i32 as usize] = dw.extract(0usize);
                private[1i32 as usize] = dw.extract(1usize);
                private[2i32 as usize] = dw.extract(2usize);
                private[3i32 as usize] = dw.extract(3usize);
                {
                    let mut k4 = 0i32;
                    while (k4 < 16i32) {
                        let mut j4 = {
                            let mut temp_2 = Vector::<f32, Const<4>>::new(0f32);
                            temp_2.insert(1usize, 0f32);
                            temp_2.insert(2usize, 0f32);
                            temp_2.insert(3usize, 0f32);
                            temp_2
                        };
                        if (k4 < nd) {
                            j4 = {
                                let mut temp_3 = Vector::<f32, Const<4>>::new(f32::reinterpret(
                                    gpu_work[(J + k4) as usize],
                                ));
                                temp_3.insert(
                                    1usize,
                                    f32::reinterpret(gpu_work[((J + k4) + 1i32) as usize]),
                                );
                                temp_3.insert(
                                    2usize,
                                    f32::reinterpret(gpu_work[((J + k4) + 2i32) as usize]),
                                );
                                temp_3.insert(
                                    3usize,
                                    f32::reinterpret(gpu_work[((J + k4) + 3i32) as usize]),
                                );
                                temp_3
                            };
                        }
                        private[4i32 as usize] = u32::reinterpret(j4.extract(0usize));
                        private[5i32 as usize] = u32::reinterpret(j4.extract(1usize));
                        private[6i32 as usize] = u32::reinterpret(j4.extract(2usize));
                        private[7i32 as usize] = u32::reinterpret(j4.extract(3usize));
                        {
                            let mut t = 0i32;
                            while (t < 4i32) {
                                let mut k = (k4 + t);
                                if (k < nd) {
                                    a0 = (a0
                                        + (f32::reinterpret(private[(4i32 + t) as usize])
                                            * f32::reinterpret(
                                                storage_0[(v
                                                    + (((private[(k4 >> 2i32) as usize]
                                                        >> ((8i32 * t) as u32))
                                                        & 255u32)
                                                        as i32))
                                                    as usize],
                                            )));
                                }
                                if ((k + 1i32) < nd) {
                                    a1 = (a1
                                        + (f32::reinterpret(
                                            private[(4i32 + (t + 1i32)) as usize],
                                        ) * f32::reinterpret(
                                            storage_0[(v
                                                + (((private[(k4 >> 2i32) as usize]
                                                    >> (((8i32 * t) + 8i32) as u32))
                                                    & 255u32)
                                                    as i32))
                                                as usize],
                                        )));
                                }
                                t = (t + 2i32);
                            }
                        }
                        k4 = (k4 + 4i32);
                    }
                }
            }
            storage_0[((((s + 2362i32) + POST_CON_DOT) + (c * 3i32)) + (q % 3i32)) as usize] =
                u32::reinterpret((a0 + a1));
            q = (q + 32i32);
        }
    }
    sync_cube();
}

#[cube]
fn total_cost_0(s: i32, lane: i32, gpu_work: &mut [u32], storage_0: &mut [u32]) -> f32 {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    let mut g = 0f32;
    {
        let mut i = lane;
        while (i < 35i32) {
            g = (g
                + ((0.5f32
                    * (f32::reinterpret(storage_0[((s + POST_MA) + i) as usize])
                        - f32::reinterpret(
                            gpu_work[((storage_0[(s + POST_QSM) as usize] as i32) + i) as usize],
                        )))
                    * (f32::reinterpret(storage_0[((s + POST_QACC) + i) as usize])
                        - f32::reinterpret(
                            gpu_work[((storage_0[(s + POST_QACC0) as usize] as i32) + i) as usize],
                        ))));
            i = (i + 32i32);
        }
    }
    {
        let mut r = lane;
        while (r < (storage_0[(s + POST_NEFC) as usize] as i32)) {
            {
                let temp_1 = f32::reinterpret(storage_0[((s + POST_EFC_JAR) + r) as usize]);
                row_eval_0(s, r, temp_1, 0i32, 1i32, 2i32, storage_0, private)
            };
            g = (g + f32::reinterpret(private[2i32 as usize]));
            r = (r + 32i32);
        }
    }
    warp_sum_0(g)
}

#[cube]
fn row_eval_0(
    s: i32,
    r: i32,
    x: f32,
    ds: i32,
    dd: i32,
    cost: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut D = f32::reinterpret(storage_0[((s + POST_EFC_D) + r) as usize]);
    let mut F = row_floss_0(s, r, storage_0);
    storage_1[cost as usize] = u32::reinterpret({
        let temp_1 = row_piece_0(r, x, D, F, ds, dd, storage_1);
        row_cost_0(temp_1, x, D, F)
    });
}

#[cube]
fn row_floss_0(s: i32, r: i32, storage_0: &mut [u32]) -> f32 {
    0f32
}

#[cube]
fn row_piece_0(r: i32, x: f32, D: f32, F: f32, ds: i32, dd: i32, storage_0: &mut [u32]) -> i32 {
    let mut c_returned = false;
    let mut c_result = 0i32;
    if !c_returned {
        if (x < 0f32) {
            storage_0[ds as usize] = u32::reinterpret((D * x));
            storage_0[dd as usize] = u32::reinterpret(D);
            c_result = 1i32;
            c_returned = true;
        }
        if !c_returned {
            storage_0[ds as usize] = u32::reinterpret(0f32);
            storage_0[dd as usize] = u32::reinterpret(0f32);
            c_result = 0i32;
            c_returned = true;
        }
    }
    c_result
}

#[cube]
fn row_cost_0(z: i32, x: f32, D: f32, F: f32) -> f32 {
    let mut c_returned = false;
    let mut c_result = 0f32;
    if !c_returned {
        c_result = (if (z == 1i32) {
            (((0.5f32 * D) * x) * x)
        } else {
            0f32
        });
        c_returned = true;
    }
    c_result
}

#[cube]
fn warp_sum_0(mut v: f32) -> f32 {
    {
        let mut o = 16i32;
        while (o > 0i32) {
            v = (v + plane_shuffle_xor(v, (o as u32)));
            o = (o >> 1i32);
        }
    }
    v
}

#[cube]
fn newton_grad_0(
    s: i32,
    lane: i32,
    forces: bool,
    mut extra: f32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    storage_0: &mut [u32],
) -> Vector<f32, Const<2>> {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    if forces {
        {
            let mut r = lane;
            while (r < (storage_0[(s + POST_NEFC) as usize] as i32)) {
                {
                    let temp_1 = f32::reinterpret(storage_0[((s + POST_EFC_JAR) + r) as usize]);
                    row_eval_0(s, r, temp_1, 0i32, 1i32, 2i32, storage_0, private)
                };
                storage_0[(((s + 2362i32) + POST_EFC_JV) + r) as usize] =
                    u32::reinterpret((-f32::reinterpret(private[0i32 as usize])));
                r = (r + 32i32);
            }
        }
    }
    sync_cube();
    {
        let temp_2 = ((s + 2362i32) + POST_EFC_JV);
        let temp_3 = ((s + 1365i32) + POST_TMP);
        rows_jtf_0(s, temp_2, temp_3, lane, atomics, gpu_work, storage_0)
    };
    let mut gn = 0f32;
    {
        let mut i = lane;
        while (i < 35i32) {
            let mut g = ((f32::reinterpret(storage_0[((s + POST_MA) + i) as usize])
                - f32::reinterpret(
                    gpu_work[((storage_0[(s + POST_QSM) as usize] as i32) + i) as usize],
                ))
                - f32::reinterpret(storage_0[(((s + 1365i32) + POST_TMP) + i) as usize]));
            storage_0[(((s + 1330i32) + POST_GRAD) + i) as usize] = u32::reinterpret(g);
            gn = (gn + (g * g));
            i = (i + 32i32);
        }
    }
    sync_cube();
    {
        let mut o = 16i32;
        while (o > 0i32) {
            gn = (gn + plane_shuffle_xor(gn, (o as u32)));
            extra = (extra + plane_shuffle_xor(extra, (o as u32)));
            o = (o >> 1i32);
        }
    }
    {
        let mut temp_4 = Vector::<f32, Const<2>>::new(f32::sqrt(gn));
        temp_4.insert(1usize, extra);
        temp_4
    }
}

#[cube]
fn rows_jtf_0(
    s: i32,
    f: i32,
    out: i32,
    lane: i32,
    atomics: &Shared<[Atomic<i32>]>,
    gpu_work: &mut [u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(5usize);
    let private = private_mem.as_mut_slice();
    let mut ncon = {
        let temp_1 = min(atomics[0i32 as usize].load(), 64i32);
        uniform_int_0(temp_1, 7i32)
    };
    {
        let mut t = 0i32;
        while (t < 2i32) {
            let mut i = (lane + (32i32 * t));
            private[t as usize] = u32::reinterpret(0f32);
            if (i < 35i32) {
                {
                    let mut r = 0i32;
                    while (r < (storage_0[(s + POST_NEFC_DOF) as usize] as i32)) {
                        let mut skip_temp_2 = false;
                        if (((storage_0[((s + POST_EFC_A) + r) as usize] as u8) as i32) != i) {
                            skip_temp_2 = true;
                        }
                        if !skip_temp_2 {
                            private[t as usize] = u32::reinterpret(
                                (f32::reinterpret(private[t as usize])
                                    + (if (r < 0i32) {
                                        f32::reinterpret(storage_0[(f + r) as usize])
                                    } else {
                                        ((((storage_0[((s + POST_EFC_B) + r) as usize] as i8)
                                            as i32)
                                            as f32)
                                            * f32::reinterpret(storage_0[(f + r) as usize]))
                                    })),
                            );
                        }
                        r = r + 1i32;
                    }
                }
            }
            t = t + 1i32;
        }
    }
    let mut below = ((1u32 << (lane as u32)) - 1u32);
    let mut CJ = (storage_0[(s + POST_CON_J) as usize] as i32);
    {
        let mut c0 = 0i32;
        while (c0 < ncon) {
            private[2i32 as usize] = u32::reinterpret(0f32);
            private[3i32 as usize] = u32::reinterpret(0f32);
            private[4i32 as usize] = u32::reinterpret(0f32);
            let mut glo = 0u32;
            let mut ghi = 0u32;
            if ((c0 + lane) < ncon) {
                {
                    let temp_3 = (c0 + lane);
                    con_force_0(s, f, temp_3, 2i32, gpu_work, storage_0, private)
                };
                let mut m = ((gpu_work[((storage_0[(s + POST_CON_MASK) as usize] as i32)
                    + ((c0 + lane) * 2i32)) as usize] as u64)
                    | ((gpu_work[(((storage_0[(s + POST_CON_MASK) as usize] as i32)
                        + ((c0 + lane) * 2i32))
                        + 1i32) as usize] as u64)
                        << 32u64));
                glo = (m as u32);
                ghi = ((m >> (32i32 as u64)) as u32);
            }
            let mut n = min(32i32, (ncon - c0));
            {
                let mut i = 0i32;
                while (i < n) {
                    let mut lo = plane_shuffle(glo, (i as u32));
                    let mut f0 =
                        plane_shuffle(f32::reinterpret(private[2i32 as usize]), (i as u32));
                    let mut f1 =
                        plane_shuffle(f32::reinterpret(private[3i32 as usize]), (i as u32));
                    let mut f2 =
                        plane_shuffle(f32::reinterpret(private[4i32 as usize]), (i as u32));
                    let mut J = (CJ + ((c0 + i) * 48i32));
                    if (((lo >> (lane as u32)) & 1u32) != 0u32) {
                        let mut k = __popc((lo & below));
                        private[0i32 as usize] = u32::reinterpret(
                            (f32::reinterpret(private[0i32 as usize])
                                + (((f0 * f32::reinterpret(gpu_work[(J + k) as usize]))
                                    + (f1
                                        * f32::reinterpret(
                                            gpu_work[(J + (16i32 + k)) as usize],
                                        )))
                                    + (f2
                                        * f32::reinterpret(
                                            gpu_work[(J + ((2i32 * 16i32) + k)) as usize],
                                        )))),
                        );
                    }
                    i = i + 1i32;
                }
            }
            {
                let mut hm = ballot((ghi != 0u32));
                while (hm != 0u32) {
                    let mut i = (__ffs((hm as i32)) - 1i32);
                    let mut lo = plane_shuffle(glo, (i as u32));
                    let mut hi = plane_shuffle(ghi, (i as u32));
                    let mut f0 =
                        plane_shuffle(f32::reinterpret(private[2i32 as usize]), (i as u32));
                    let mut f1 =
                        plane_shuffle(f32::reinterpret(private[3i32 as usize]), (i as u32));
                    let mut f2 =
                        plane_shuffle(f32::reinterpret(private[4i32 as usize]), (i as u32));
                    let mut J = (CJ + ((c0 + i) * 48i32));
                    if (((hi >> (lane as u32)) & 1u32) != 0u32) {
                        let mut k = (__popc(lo) + __popc((hi & below)));
                        private[1i32 as usize] = u32::reinterpret(
                            (f32::reinterpret(private[1i32 as usize])
                                + (((f0 * f32::reinterpret(gpu_work[(J + k) as usize]))
                                    + (f1
                                        * f32::reinterpret(
                                            gpu_work[(J + (16i32 + k)) as usize],
                                        )))
                                    + (f2
                                        * f32::reinterpret(
                                            gpu_work[(J + ((2i32 * 16i32) + k)) as usize],
                                        )))),
                        );
                    }
                    hm = (hm & (hm - 1u32));
                }
            }
            c0 = (c0 + 32i32);
        }
    }
    {
        let mut t = 0i32;
        while (t < 2i32) {
            if ((lane + (32i32 * t)) < 35i32) {
                storage_0[(out + (lane + (32i32 * t))) as usize] =
                    u32::reinterpret(f32::reinterpret(private[t as usize]));
            }
            t = t + 1i32;
        }
    }
    sync_cube();
}

#[cube]
fn con_force_0(
    s: i32,
    f: i32,
    c: i32,
    g: i32,
    gpu_work: &mut [u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut fr = (f + ((storage_0[((s + POST_CON_ROW) + c) as usize] as u16) as i32));
    let mut nr = ((storage_0[((s + POST_CON_NROW) + c) as usize] as u8) as i32);
    let mut f0 = (if (nr > 0i32) {
        f32::reinterpret(storage_0[fr as usize])
    } else {
        0f32
    });
    let mut f1 = (if (nr > 1i32) {
        f32::reinterpret(storage_0[(fr + 1i32) as usize])
    } else {
        0f32
    });
    let mut f2 = (if (nr > 2i32) {
        f32::reinterpret(storage_0[(fr + 2i32) as usize])
    } else {
        0f32
    });
    let mut f3 = (if (nr > 3i32) {
        f32::reinterpret(storage_0[(fr + 3i32) as usize])
    } else {
        0f32
    });
    let mut mu = (if (((storage_0[((s + POST_CON_DIM) + c) as usize] as u8) as i32) == 3i32) {
        f32::reinterpret(gpu_work[((storage_0[(s + POST_CON_MU) as usize] as i32) + c) as usize])
    } else {
        0f32
    });
    storage_1[g as usize] = u32::reinterpret((((f0 + f1) + f2) + f3));
    storage_1[(g + 1i32) as usize] = u32::reinterpret((mu * (f0 - f1)));
    storage_1[(g + 2i32) as usize] = u32::reinterpret((mu * (f2 - f3)));
}

#[cube]
fn chol_resolve_0(L: i32, b: i32, lane: i32, cb: i32, storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(11usize);
    let private = private_mem.as_mut_slice();
    let mut r = lane;
    let mut rinv = cb;
    storage_0[(rinv + r) as usize] = u32::reinterpret(
        (1f32 / f32::reinterpret(storage_0[(L + (((r * (r + 1i32)) / 2i32) + r)) as usize])),
    );
    if (r < (35i32 - 32i32)) {
        storage_0[(rinv + (32i32 + r)) as usize] = u32::reinterpret(
            (1f32
                / f32::reinterpret(
                    storage_0[(L + ((((32i32 + r) * ((32i32 + r) + 1i32)) / 2i32) + (32i32 + r)))
                        as usize],
                )),
        );
    }
    let mut r1 = min((32i32 + r), (35i32 - 1i32));
    let mut y = f32::reinterpret(storage_0[(b + r) as usize]);
    let mut y1 = f32::reinterpret(storage_0[(b + r1) as usize]);
    let mut tr = (((r * (r + 1i32)) / 2i32) + 0i32);
    let mut tr1 = (((r1 * (r1 + 1i32)) / 2i32) + 0i32);
    sync_cube();
    {
        let mut kb = 0i32;
        while (kb < 32i32) {
            {
                let mut j = 0i32;
                while (j < 8i32) {
                    private[j as usize] = u32::reinterpret(plane_shuffle(y, ((kb + j) as u32)));
                    j = j + 1i32;
                }
            }
            {
                let mut j = 0i32;
                while (j < 8i32) {
                    let mut t = f32::reinterpret(private[j as usize]);
                    {
                        let mut i = 0i32;
                        while (i < j) {
                            t = fma(
                                (-f32::reinterpret(
                                    storage_0[(L
                                        + ((((kb + j) * ((kb + j) + 1i32)) / 2i32) + (kb + i)))
                                        as usize],
                                )),
                                f32::reinterpret(private[i as usize]),
                                t,
                            );
                            i = i + 1i32;
                        }
                    }
                    private[j as usize] = u32::reinterpret(
                        (t * f32::reinterpret(storage_0[(rinv + (kb + j)) as usize])),
                    );
                    j = j + 1i32;
                }
            }
            {
                let mut j = 0i32;
                while (j < 8i32) {
                    y = (if (r >= (kb + 8i32)) {
                        fma(
                            (-f32::reinterpret(storage_0[(L + (tr + min((kb + j), r))) as usize])),
                            f32::reinterpret(private[j as usize]),
                            y,
                        )
                    } else {
                        (if (r == (kb + j)) {
                            f32::reinterpret(private[j as usize])
                        } else {
                            y
                        })
                    });
                    y1 = fma(
                        (-f32::reinterpret(storage_0[(L + ((tr1 + kb) + j)) as usize])),
                        f32::reinterpret(private[j as usize]),
                        y1,
                    );
                    j = j + 1i32;
                }
            }
            kb = (kb + 8i32);
        }
    }
    {
        let mut t = 0i32;
        while (t < (35i32 - 32i32)) {
            let mut u = plane_shuffle(y1, (t as u32));
            {
                let mut i = 0i32;
                while (i < t) {
                    u = fma(
                        (-f32::reinterpret(
                            storage_0[(L
                                + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + (32i32 + i)))
                                as usize],
                        )),
                        f32::reinterpret(private[(8i32 + i) as usize]),
                        u,
                    );
                    i = i + 1i32;
                }
            }
            private[(8i32 + t) as usize] =
                u32::reinterpret((u * f32::reinterpret(storage_0[(rinv + (32i32 + t)) as usize])));
            t = t + 1i32;
        }
    }
    {
        let mut t = ((35i32 - 32i32) - 1i32).runtime();
        while (t >= 0i32) {
            let mut u = f32::reinterpret(private[(8i32 + t) as usize]);
            {
                let mut i = (t + 1i32);
                while (i < (35i32 - 32i32)) {
                    u = fma(
                        (-f32::reinterpret(
                            storage_0[(L
                                + ((((32i32 + i) * ((32i32 + i) + 1i32)) / 2i32) + (32i32 + t)))
                                as usize],
                        )),
                        f32::reinterpret(private[(8i32 + i) as usize]),
                        u,
                    );
                    i = i + 1i32;
                }
            }
            private[(8i32 + t) as usize] =
                u32::reinterpret((u * f32::reinterpret(storage_0[(rinv + (32i32 + t)) as usize])));
            t = t - 1i32;
        }
    }
    {
        let mut t = 0i32;
        while (t < (35i32 - 32i32)) {
            y = fma(
                (-f32::reinterpret(
                    storage_0[(L + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + r)) as usize],
                )),
                f32::reinterpret(private[(8i32 + t) as usize]),
                y,
            );
            t = t + 1i32;
        }
    }
    y = chol_back32_0(L, rinv, y, lane, storage_0);
    storage_0[(b + r) as usize] = u32::reinterpret(y);
    if (lane == 0i32) {
        {
            let mut t = 0i32;
            while (t < (35i32 - 32i32)) {
                storage_0[(b + (32i32 + t)) as usize] =
                    u32::reinterpret(f32::reinterpret(private[(8i32 + t) as usize]));
                t = t + 1i32;
            }
        }
    }
    sync_cube();
}

#[cube]
fn chol_back32_0(L: i32, rinv: i32, mut y: f32, lane: i32, storage_0: &mut [u32]) -> f32 {
    let mut private_mem = Array::<u32>::new(8usize);
    let private = private_mem.as_mut_slice();
    {
        let mut kb = 24i32;
        while (kb >= 0i32) {
            {
                let mut j = 0i32;
                while (j < 8i32) {
                    private[j as usize] = u32::reinterpret(plane_shuffle(y, ((kb + j) as u32)));
                    j = j + 1i32;
                }
            }
            {
                let mut j = 7i32;
                while (j >= 0i32) {
                    let mut t = f32::reinterpret(private[j as usize]);
                    {
                        let mut i = (j + 1i32);
                        while (i < 8i32) {
                            t = fma(
                                (-f32::reinterpret(
                                    storage_0[(L
                                        + ((((kb + i) * ((kb + i) + 1i32)) / 2i32) + (kb + j)))
                                        as usize],
                                )),
                                f32::reinterpret(private[i as usize]),
                                t,
                            );
                            i = i + 1i32;
                        }
                    }
                    private[j as usize] = u32::reinterpret(
                        (t * f32::reinterpret(storage_0[(rinv + (kb + j)) as usize])),
                    );
                    j = j - 1i32;
                }
            }
            {
                let mut j = 0i32;
                while (j < 8i32) {
                    y = (if (lane < kb) {
                        fma(
                            (-f32::reinterpret(
                                storage_0[(L
                                    + ((((kb + j) * ((kb + j) + 1i32)) / 2i32)
                                        + min(lane, (kb + j))))
                                    as usize],
                            )),
                            f32::reinterpret(private[j as usize]),
                            y,
                        )
                    } else {
                        (if (lane == (kb + j)) {
                            f32::reinterpret(private[j as usize])
                        } else {
                            y
                        })
                    });
                    j = j + 1i32;
                }
            }
            kb = (kb - 8i32);
        }
    }
    y
}

#[cube]
fn hessian_0(
    s: i32,
    ncon: i32,
    world: u64,
    grp0: u32,
    grp1: u32,
    lane: i32,
    gpu_work: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(55usize);
    let private = private_mem.as_mut_slice();
    {
        let mut k = 0i32;
        while (k < ((((35i32 * (35i32 + 1i32)) / 2i32) + 31i32) / 32i32)) {
            if ((lane + (32i32 * k)) < ((35i32 * (35i32 + 1i32)) / 2i32)) {
                private[k as usize] = u32::reinterpret(f32::reinterpret(
                    storage_0[((s + POST_M) + (lane + (32i32 * k))) as usize],
                ));
            }
            k = k + 1i32;
        }
    }
    {
        let mut k = 0i32;
        while (k < 2i32) {
            {
                let mut t = 0i32;
                while (t < 3i32) {
                    let mut e = model[(TABLE_HCOL + ((((3i32 * k) + t) * 32i32) + lane)) as usize];
                    private[((20i32 + (k * 3i32)) + t) as usize] =
                        ((e & (255i32 as u32)) as i32) as u32;
                    private[(26i32 + k) as usize] =
                        (((e >> (8i32 as u32)) & (255i32 as u32)) as i32) as u32;
                    private[((28i32 + (k * 3i32)) + t) as usize] =
                        ((e >> (16i32 as u32)) as i32) as u32;
                    t = t + 1i32;
                }
            }
            k = k + 1i32;
        }
    }
    let mut act = 0u64;
    {
        let mut c0 = 0i32;
        while (c0 < ncon) {
            let mut c = (c0 + lane);
            let mut on = false;
            if (c < ncon) {
                let mut r0 = ((storage_0[((s + POST_CON_ROW) + c) as usize] as u16) as i32);
                let mut nr = ((storage_0[((s + POST_CON_NROW) + c) as usize] as u8) as i32);
                {
                    let mut k = 0i32;
                    while (k < 4i32) {
                        let mut r = (if (nr > k) { (r0 + k) } else { 0i32 });
                        let mut jar =
                            f32::reinterpret(storage_0[((s + POST_EFC_JAR) + r) as usize]);
                        let mut D = f32::reinterpret(storage_0[((s + POST_EFC_D) + r) as usize]);
                        private[(34i32 + k) as usize] = u32::reinterpret(
                            (if (if (nr > k) { (jar < 0f32) } else { false }) {
                                D
                            } else {
                                0f32
                            }),
                        );
                        k = k + 1i32;
                    }
                }
                let mut d0 = f32::reinterpret(private[34i32 as usize]);
                let mut d1 = f32::reinterpret(private[35i32 as usize]);
                let mut d2 = f32::reinterpret(private[36i32 as usize]);
                let mut d3 = f32::reinterpret(private[37i32 as usize]);
                let mut mu =
                    (if (((storage_0[((s + POST_CON_DIM) + c) as usize] as u8) as i32) == 3i32) {
                        f32::reinterpret(
                            gpu_work[((storage_0[(s + POST_CON_MU) as usize] as i32) + c) as usize],
                        )
                    } else {
                        0f32
                    });
                storage_0[(((s + 2362i32) + POST_CON_C) + (c * 5i32)) as usize] =
                    u32::reinterpret((((d0 + d1) + d2) + d3));
                storage_0[((((s + 2362i32) + POST_CON_C) + (c * 5i32)) + 1i32) as usize] =
                    u32::reinterpret((mu * (d0 - d1)));
                storage_0[((((s + 2362i32) + POST_CON_C) + (c * 5i32)) + 2i32) as usize] =
                    u32::reinterpret(((mu * mu) * (d0 + d1)));
                storage_0[((((s + 2362i32) + POST_CON_C) + (c * 5i32)) + 3i32) as usize] =
                    u32::reinterpret((mu * (d2 - d3)));
                storage_0[((((s + 2362i32) + POST_CON_C) + (c * 5i32)) + 4i32) as usize] =
                    u32::reinterpret(((mu * mu) * (d2 + d3)));
                on = ((((d0 + d1) + d2) + d3) != 0f32);
            }
            act = (act | ((ballot(on) as u64) << (c0 as u64)));
            c0 = (c0 + 32i32);
        }
    }
    {
        let mut k = 0i32;
        while (k < ((((35i32 * (35i32 + 1i32)) / 2i32) + 31i32) / 32i32)) {
            if ((lane + (32i32 * k)) < ((35i32 * (35i32 + 1i32)) / 2i32)) {
                storage_0[((s + POST_L) + (lane + (32i32 * k))) as usize] =
                    u32::reinterpret(f32::reinterpret(private[k as usize]));
            }
            k = k + 1i32;
        }
    }
    let mut ndof = {
        let temp_1 = (storage_0[(s + POST_NEFC_DOF) as usize] as i32);
        uniform_int_0(temp_1, 8i32)
    };
    {
        sync_cube();
        {
            let mut r = lane;
            while (r < ndof) {
                {
                    let temp_2 = f32::reinterpret(storage_0[((s + POST_EFC_JAR) + r) as usize]);
                    row_eval_0(s, r, temp_2, 38i32, 39i32, 40i32, storage_0, private)
                };
                storage_0[((s + POST_L)
                    + (((((storage_0[((s + POST_EFC_A) + r) as usize] as u8) as i32)
                        * (((storage_0[((s + POST_EFC_A) + r) as usize] as u8) as i32) + 1i32))
                        / 2i32)
                        + ((storage_0[((s + POST_EFC_A) + r) as usize] as u8) as i32)))
                    as usize] = u32::reinterpret(
                    (f32::reinterpret(
                        storage_0[((s + POST_L)
                            + (((((storage_0[((s + POST_EFC_A) + r) as usize] as u8) as i32)
                                * (((storage_0[((s + POST_EFC_A) + r) as usize] as u8) as i32)
                                    + 1i32))
                                / 2i32)
                                + ((storage_0[((s + POST_EFC_A) + r) as usize] as u8) as i32)))
                            as usize],
                    ) + f32::reinterpret(private[39i32 as usize])),
                );
                r = (r + 32i32);
            }
        }
    }
    sync_cube();
    {
        let mut todo = (act & world);
        let mut rest = (act & (!world));
        while ((todo | rest) != 0u64) {
            let mut w = (todo != 0u64);
            let mut m64 = (if w { todo } else { rest });
            let mut c0 = (if ((m64 as u32) != 0u32) { 0i32 } else { 32i32 });
            let mut m = ((m64 >> (c0 as u64)) as u32);
            let mut c = (__ffs((m as i32)) - 1i32);
            let mut gw =
                ballot(((((if (c0 != 0i32) { grp1 } else { grp0 }) >> (c as u32)) & 1u32) != 0u32));
            let mut gm = (if w { (m & gw) } else { (1u32 << (c as u32)) });
            if w {
                todo = (todo & (!((gm as u64) << (c0 as u64))));
            } else {
                rest = (rest & (!((gm as u64) << (c0 as u64))));
                sync_cube();
            }
            let mut nd = ((storage_0[((s + POST_CON_ND) + (c0 + c)) as usize] as u8) as i32);
            let mut dof = ((storage_0[(s + POST_CON_DOF) as usize] as i32) + ((c0 + c) * 16i32));
            private[44i32 as usize] = (0i32) as u32;
            private[45i32 as usize] = (12i32) as u32;
            {
                let mut k = 0i32;
                while (k < 2i32) {
                    if (nd <= (private[(44i32 + k) as usize] as i32)) {
                        break;
                    }
                    let mut db = ((gpu_work[(dof + (private[(26i32 + k) as usize] as i32)) as usize]
                        as u8) as i32);
                    {
                        let mut t = 0i32;
                        while (t < 3i32) {
                            let mut da = ((gpu_work[(dof
                                + (private[((20i32 + (k * 3i32)) + t) as usize] as i32))
                                as usize] as u8) as i32);
                            private[(46i32 + t) as usize] =
                                (((da * (da + 1i32)) / 2i32) + db) as u32;
                            private[(49i32 + t) as usize] = u32::reinterpret(0f32);
                            if (nd > (private[((28i32 + (k * 3i32)) + t) as usize] as i32)) {
                                private[(52i32 + t) as usize] = u32::reinterpret(f32::reinterpret(
                                    storage_0[((s + POST_L)
                                        + (private[(46i32 + t) as usize] as i32))
                                        as usize],
                                ));
                            }
                            t = t + 1i32;
                        }
                    }
                    let mut mm = gm;
                    let mut c_in = (__ffs((mm as i32)) - 1i32);
                    mm = (mm & (mm - 1u32));
                    {
                        let mut i = c_in;
                        while (i >= 0i32) {
                            c_in = (__ffs((mm as i32)) - 1i32);
                            mm = (mm & (mm - 1u32));
                            let mut cc = (c0 + i);
                            let mut b = (private[(26i32 + k) as usize] as i32);
                            let mut C = (((s + 2362i32) + POST_CON_C) + (cc * 5i32));
                            let mut Jn =
                                ((storage_0[(s + POST_CON_J) as usize] as i32) + (cc * 48i32));
                            let mut Ja = (((storage_0[(s + POST_CON_J) as usize] as i32)
                                + (cc * 48i32))
                                + (1i32 * 16i32));
                            let mut Jb = (((storage_0[(s + POST_CON_J) as usize] as i32)
                                + (cc * 48i32))
                                + (2i32 * 16i32));
                            let mut j0 = f32::reinterpret(gpu_work[(Jn + b) as usize]);
                            let mut j1 = f32::reinterpret(gpu_work[(Ja + b) as usize]);
                            let mut j2 = f32::reinterpret(gpu_work[(Jb + b) as usize]);
                            let mut g0 = (((f32::reinterpret(storage_0[C as usize]) * j0)
                                + (f32::reinterpret(storage_0[(C + 1i32) as usize]) * j1))
                                + (f32::reinterpret(storage_0[(C + 3i32) as usize]) * j2));
                            let mut g1 = ((f32::reinterpret(storage_0[(C + 1i32) as usize]) * j0)
                                + (f32::reinterpret(storage_0[(C + 2i32) as usize]) * j1));
                            let mut g2 = ((f32::reinterpret(storage_0[(C + 3i32) as usize]) * j0)
                                + (f32::reinterpret(storage_0[(C + 4i32) as usize]) * j2));
                            {
                                let mut t = 0i32;
                                while (t < 3i32) {
                                    let mut a =
                                        (private[((20i32 + (k * 3i32)) + t) as usize] as i32);
                                    private[(49i32 + t) as usize] = u32::reinterpret(fma(
                                        f32::reinterpret(gpu_work[(Jb + a) as usize]),
                                        g2,
                                        fma(
                                            f32::reinterpret(gpu_work[(Ja + a) as usize]),
                                            g1,
                                            fma(
                                                f32::reinterpret(gpu_work[(Jn + a) as usize]),
                                                g0,
                                                f32::reinterpret(private[(49i32 + t) as usize]),
                                            ),
                                        ),
                                    ));
                                    t = t + 1i32;
                                }
                            }
                            i = c_in;
                        }
                    }
                    {
                        let mut t = 0i32;
                        while (t < 3i32) {
                            if (nd > (private[((28i32 + (k * 3i32)) + t) as usize] as i32)) {
                                storage_0[((s + POST_L) + (private[(46i32 + t) as usize] as i32))
                                    as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(52i32 + t) as usize])
                                        + f32::reinterpret(private[(49i32 + t) as usize])),
                                );
                            }
                            t = t + 1i32;
                        }
                    }
                    k = k + 1i32;
                }
            }
        }
    }
}

#[cube]
fn chol_solve_bcast_0(A: i32, L: i32, b: i32, lane: i32, cb: i32, storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(60usize);
    let private = private_mem.as_mut_slice();
    let mut r = lane;
    {
        let mut j = 0i32;
        while (j < 32i32) {
            private[j as usize] = u32::reinterpret(
                (if (j <= r) {
                    f32::reinterpret(storage_0[(A + (((r * (r + 1i32)) / 2i32) + j)) as usize])
                } else {
                    0f32
                }),
            );
            j = j + 1i32;
        }
    }
    {
        let mut t = 0i32;
        while (t < (35i32 - 32i32)) {
            private[(32i32 + t) as usize] = u32::reinterpret(f32::reinterpret(
                storage_0[(A + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + r)) as usize],
            ));
            private[(41i32 + t) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[(b + (32i32 + t)) as usize]));
            {
                let mut u = 0i32;
                while (u <= t) {
                    private[(35i32 + (((t * (t + 1i32)) / 2i32) + u)) as usize] =
                        u32::reinterpret(f32::reinterpret(
                            storage_0[(A
                                + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + (32i32 + u)))
                                as usize],
                        ));
                    u = u + 1i32;
                }
            }
            t = t + 1i32;
        }
    }
    let mut y = f32::reinterpret(storage_0[(b + r) as usize]);
    let mut myinv = 0f32;
    sync_cube();
    let mut dn = f32::reinterpret(private[0i32 as usize]);
    {
        let mut k = 0i32;
        while (k < 32i32) {
            let mut buf = (cb + ((k & 1i32) * 36i32));
            let mut dkk = max(plane_shuffle(dn, (k as u32)), 1.0e-30f32);
            let mut inv = rsqrt_normal_0(dkk);
            inv = (inv * fma((-((0.5f32 * dkk) * inv)), inv, 1.5f32));
            let mut d = (dkk * inv);
            let mut l = (if (r > k) {
                (f32::reinterpret(private[0i32 as usize]) * inv)
            } else {
                (if (r == k) { d } else { 0f32 })
            });
            if (r >= k) {
                storage_0[(L + (((r * (r + 1i32)) / 2i32) + k)) as usize] = u32::reinterpret(l);
            }
            if (r == k) {
                myinv = inv;
                y = (y * inv);
                private[44i32 as usize] = u32::reinterpret(0f32);
                private[45i32 as usize] = u32::reinterpret(0f32);
                private[46i32 as usize] = u32::reinterpret(0f32);
                private[47i32 as usize] = u32::reinterpret(y);
                {
                    let mut t = 0i32;
                    while (t < (35i32 - 32i32)) {
                        private[(32i32 + t) as usize] = u32::reinterpret(
                            (f32::reinterpret(private[(32i32 + t) as usize]) * inv),
                        );
                        storage_0
                            [(L + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + k)) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(32i32 + t) as usize]));
                        private[(44i32 + t) as usize] =
                            u32::reinterpret(f32::reinterpret(private[(32i32 + t) as usize]));
                        t = t + 1i32;
                    }
                }
                let temp_2 = {
                    let mut temp_1 =
                        Vector::<f32, Const<4>>::new(f32::reinterpret(private[44i32 as usize]));
                    temp_1.insert(1usize, f32::reinterpret(private[45i32 as usize]));
                    temp_1.insert(2usize, f32::reinterpret(private[46i32 as usize]));
                    temp_1.insert(3usize, f32::reinterpret(private[47i32 as usize]));
                    temp_1
                };
                storage_0[buf as usize] = u32::reinterpret(temp_2.extract(0usize));
                storage_0[(buf + 1i32) as usize] = u32::reinterpret(temp_2.extract(1usize));
                storage_0[(buf + 2i32) as usize] = u32::reinterpret(temp_2.extract(2usize));
                storage_0[(buf + 3i32) as usize] = u32::reinterpret(temp_2.extract(3usize));
                l = 0f32;
            }
            if (r > k) {
                storage_0[(buf + (((4i32 + r) - k) - 1i32)) as usize] = u32::reinterpret(l);
            }
            dn = fma((-l), l, f32::reinterpret(private[1i32 as usize]));
            sync_cube();
            let mut tv = {
                let mut temp_3 =
                    Vector::<f32, Const<4>>::new(f32::reinterpret(storage_0[buf as usize]));
                temp_3.insert(1usize, f32::reinterpret(storage_0[(buf + 1i32) as usize]));
                temp_3.insert(2usize, f32::reinterpret(storage_0[(buf + 2i32) as usize]));
                temp_3.insert(3usize, f32::reinterpret(storage_0[(buf + 3i32) as usize]));
                temp_3
            };
            private[48i32 as usize] = u32::reinterpret(tv.extract(0usize));
            private[49i32 as usize] = u32::reinterpret(tv.extract(1usize));
            private[50i32 as usize] = u32::reinterpret(tv.extract(2usize));
            y = fma((-l), tv.extract(3usize), y);
            {
                let mut t = 0i32;
                while (t < (35i32 - 32i32)) {
                    private[(32i32 + t) as usize] = u32::reinterpret(fma(
                        (-f32::reinterpret(private[(48i32 + t) as usize])),
                        l,
                        f32::reinterpret(private[(32i32 + t) as usize]),
                    ));
                    private[(41i32 + t) as usize] = u32::reinterpret(fma(
                        (-f32::reinterpret(private[(48i32 + t) as usize])),
                        tv.extract(3usize),
                        f32::reinterpret(private[(41i32 + t) as usize]),
                    ));
                    {
                        let mut u = 0i32;
                        while (u <= t) {
                            private[(35i32 + (((t * (t + 1i32)) / 2i32) + u)) as usize] =
                                u32::reinterpret(fma(
                                    (-f32::reinterpret(private[(48i32 + t) as usize])),
                                    f32::reinterpret(private[(48i32 + u) as usize]),
                                    f32::reinterpret(
                                        private[(35i32 + (((t * (t + 1i32)) / 2i32) + u)) as usize],
                                    ),
                                ));
                            u = u + 1i32;
                        }
                    }
                    t = t + 1i32;
                }
            }
            {
                let mut g = 1i32;
                while (g < 32i32) {
                    let mut c = {
                        let mut temp_4 = Vector::<f32, Const<4>>::new(f32::reinterpret(
                            storage_0[(((buf + 4i32) + g) + (-(1i32 as i32))) as usize],
                        ));
                        temp_4.insert(
                            1usize,
                            f32::reinterpret(
                                storage_0
                                    [((((buf + 4i32) + g) + (-(1i32 as i32))) + 1i32) as usize],
                            ),
                        );
                        temp_4.insert(
                            2usize,
                            f32::reinterpret(
                                storage_0
                                    [((((buf + 4i32) + g) + (-(1i32 as i32))) + 2i32) as usize],
                            ),
                        );
                        temp_4.insert(
                            3usize,
                            f32::reinterpret(
                                storage_0
                                    [((((buf + 4i32) + g) + (-(1i32 as i32))) + 3i32) as usize],
                            ),
                        );
                        temp_4
                    };
                    private[(g - 1i32) as usize] = u32::reinterpret(fma(
                        (-l),
                        c.extract(0usize),
                        f32::reinterpret(private[g as usize]),
                    ));
                    if ((g + 1i32) < 32i32) {
                        private[g as usize] = u32::reinterpret(fma(
                            (-l),
                            c.extract(1usize),
                            f32::reinterpret(private[(g + 1i32) as usize]),
                        ));
                    }
                    if ((g + 2i32) < 32i32) {
                        private[(g + 1i32) as usize] = u32::reinterpret(fma(
                            (-l),
                            c.extract(2usize),
                            f32::reinterpret(private[(g + 2i32) as usize]),
                        ));
                    }
                    if ((g + 3i32) < 32i32) {
                        private[(g + 2i32) as usize] = u32::reinterpret(fma(
                            (-l),
                            c.extract(3usize),
                            f32::reinterpret(private[(g + 3i32) as usize]),
                        ));
                    }
                    g = (g + 4i32);
                }
            }
            k = k + 1i32;
        }
    }
    {
        let mut t = 0i32;
        while (t < (35i32 - 32i32)) {
            let mut s =
                f32::reinterpret(private[(35i32 + (((t * (t + 1i32)) / 2i32) + t)) as usize]);
            {
                let mut u = 0i32;
                while (u < t) {
                    s = fma(
                        (-f32::reinterpret(
                            private[(35i32 + (((t * (t + 1i32)) / 2i32) + u)) as usize],
                        )),
                        f32::reinterpret(
                            private[(35i32 + (((t * (t + 1i32)) / 2i32) + u)) as usize],
                        ),
                        s,
                    );
                    u = u + 1i32;
                }
            }
            let mut dkk = max(s, 1.0e-30f32);
            let mut inv = rsqrt_normal_0(dkk);
            inv = (inv * fma((-((0.5f32 * dkk) * inv)), inv, 1.5f32));
            private[(51i32 + t) as usize] = u32::reinterpret((dkk * inv));
            private[(54i32 + t) as usize] = u32::reinterpret(inv);
            {
                let mut v = (t + 1i32);
                while (v < (35i32 - 32i32)) {
                    let mut e = f32::reinterpret(
                        private[(35i32 + (((v * (v + 1i32)) / 2i32) + t)) as usize],
                    );
                    {
                        let mut u = 0i32;
                        while (u < t) {
                            e = fma(
                                (-f32::reinterpret(
                                    private[(35i32 + (((v * (v + 1i32)) / 2i32) + u)) as usize],
                                )),
                                f32::reinterpret(
                                    private[(35i32 + (((t * (t + 1i32)) / 2i32) + u)) as usize],
                                ),
                                e,
                            );
                            u = u + 1i32;
                        }
                    }
                    private[(35i32 + (((v * (v + 1i32)) / 2i32) + t)) as usize] =
                        u32::reinterpret((e * inv));
                    v = v + 1i32;
                }
            }
            let mut yt = f32::reinterpret(private[(41i32 + t) as usize]);
            {
                let mut u = 0i32;
                while (u < t) {
                    yt = fma(
                        (-f32::reinterpret(
                            private[(35i32 + (((t * (t + 1i32)) / 2i32) + u)) as usize],
                        )),
                        f32::reinterpret(private[(57i32 + u) as usize]),
                        yt,
                    );
                    u = u + 1i32;
                }
            }
            private[(57i32 + t) as usize] = u32::reinterpret((yt * inv));
            t = t + 1i32;
        }
    }
    if (lane == 0i32) {
        {
            let mut t = 0i32;
            while (t < (35i32 - 32i32)) {
                {
                    let mut u = 0i32;
                    while (u < t) {
                        storage_0[(L
                            + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + (32i32 + u)))
                            as usize] = u32::reinterpret(f32::reinterpret(
                            private[(35i32 + (((t * (t + 1i32)) / 2i32) + u)) as usize],
                        ));
                        u = u + 1i32;
                    }
                }
                storage_0[(L + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + (32i32 + t)))
                    as usize] = u32::reinterpret(f32::reinterpret(private[(51i32 + t) as usize]));
                t = t + 1i32;
            }
        }
    }
    {
        let mut t = ((35i32 - 32i32) - 1i32).runtime();
        while (t >= 0i32) {
            let mut x = f32::reinterpret(private[(57i32 + t) as usize]);
            {
                let mut v = (t + 1i32);
                while (v < (35i32 - 32i32)) {
                    x = fma(
                        (-f32::reinterpret(
                            private[(35i32 + (((v * (v + 1i32)) / 2i32) + t)) as usize],
                        )),
                        f32::reinterpret(private[(57i32 + v) as usize]),
                        x,
                    );
                    v = v + 1i32;
                }
            }
            private[(57i32 + t) as usize] =
                u32::reinterpret((x * f32::reinterpret(private[(54i32 + t) as usize])));
            t = t - 1i32;
        }
    }
    {
        let mut t = 0i32;
        while (t < (35i32 - 32i32)) {
            y = fma(
                (-f32::reinterpret(private[(32i32 + t) as usize])),
                f32::reinterpret(private[(57i32 + t) as usize]),
                y,
            );
            t = t + 1i32;
        }
    }
    sync_cube();
    {
        let mut k = 31i32;
        while (k >= 0i32) {
            let mut xk = plane_shuffle((y * myinv), (k as u32));
            let mut lk = (if (r < k) {
                f32::reinterpret(storage_0[(L + (((k * (k + 1i32)) / 2i32) + r)) as usize])
            } else {
                0f32
            });
            y = (if (r == k) { xk } else { fma((-lk), xk, y) });
            k = k - 1i32;
        }
    }
    storage_0[(b + r) as usize] = u32::reinterpret(y);
    if (lane == 0i32) {
        {
            let mut t = 0i32;
            while (t < (35i32 - 32i32)) {
                storage_0[(b + (32i32 + t)) as usize] =
                    u32::reinterpret(f32::reinterpret(private[(57i32 + t) as usize]));
                t = t + 1i32;
            }
        }
    }
    sync_cube();
}

#[cube]
fn rsqrt_normal_0(x: f32) -> f32 {
    let mut r = 0f32;
    r = (1f32 / f32::sqrt(x));
    r
}

#[cube]
fn zone_word_0(s: i32, lane: i32, storage_0: &mut [u32]) -> u32 {
    let mut z = 0u32;
    let mut nefc = {
        let temp_1 = (storage_0[(s + POST_NEFC) as usize] as i32);
        uniform_int_0(temp_1, 8i32)
    };
    {
        let mut r0 = 0i32;
        while (r0 < nefc) {
            let mut r = (r0 + lane);
            let mut b = ballot(
                (if (r < nefc) {
                    ({
                        let temp_2 = f32::reinterpret(storage_0[((s + POST_EFC_JAR) + r) as usize]);
                        row_zone_0(s, r, temp_2, storage_0)
                    } == 1i32)
                } else {
                    false
                }),
            );
            if (lane == (r0 >> 5i32)) {
                z = b;
            }
            r0 = (r0 + 32i32);
        }
    }
    z
}

#[cube]
fn row_zone_0(s: i32, r: i32, x: f32, storage_0: &mut [u32]) -> i32 {
    let mut private_mem = Array::<u32>::new(2usize);
    let private = private_mem.as_mut_slice();
    {
        let temp_1 = f32::reinterpret(storage_0[((s + POST_EFC_D) + r) as usize]);
        let temp_2 = row_floss_0(s, r, storage_0);
        row_piece_0(r, x, temp_1, temp_2, 0i32, 1i32, private)
    }
}

#[cube]
fn chol_tree_factor_1(A: i32, L: i32, copy: i32, lane: i32, storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(70usize);
    let private = private_mem.as_mut_slice();
    sync_cube();
    let mut bit = (1u32 << (lane as u32));
    private[0i32 as usize] = u32::reinterpret(
        (if ((1u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((0i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[35i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(
        (if ((3u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((1i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[36i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(
        (if ((7u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((3i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[37i32 as usize] = u32::reinterpret(0f32);
    private[3i32 as usize] = u32::reinterpret(
        (if ((15u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((6i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[38i32 as usize] = u32::reinterpret(0f32);
    private[4i32 as usize] = u32::reinterpret(
        (if ((31u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((10i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[39i32 as usize] = u32::reinterpret(0f32);
    private[5i32 as usize] = u32::reinterpret(
        (if ((63u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((15i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[40i32 as usize] = u32::reinterpret(0f32);
    private[6i32 as usize] = u32::reinterpret(
        (if ((127u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((21i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[41i32 as usize] = u32::reinterpret(0f32);
    private[7i32 as usize] = u32::reinterpret(
        (if ((255u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((28i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[42i32 as usize] = u32::reinterpret(0f32);
    private[8i32 as usize] = u32::reinterpret(
        (if ((511u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((36i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[43i32 as usize] = u32::reinterpret(0f32);
    private[9i32 as usize] = u32::reinterpret(
        (if ((1023u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((45i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[44i32 as usize] = u32::reinterpret(0f32);
    private[10i32 as usize] = u32::reinterpret(
        (if ((2047u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((55i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[45i32 as usize] = u32::reinterpret(0f32);
    private[11i32 as usize] = u32::reinterpret(
        (if ((4095u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((66i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[46i32 as usize] = u32::reinterpret(0f32);
    private[12i32 as usize] = u32::reinterpret(
        (if ((4159u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((78i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[47i32 as usize] = u32::reinterpret(0f32);
    private[13i32 as usize] = u32::reinterpret(
        (if ((12351u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((91i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[48i32 as usize] = u32::reinterpret(0f32);
    private[14i32 as usize] = u32::reinterpret(
        (if ((28735u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((105i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[49i32 as usize] = u32::reinterpret(0f32);
    private[15i32 as usize] = u32::reinterpret(
        (if ((61503u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((120i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[50i32 as usize] = u32::reinterpret(0f32);
    private[16i32 as usize] = u32::reinterpret(
        (if ((127039u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((136i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[51i32 as usize] = u32::reinterpret(0f32);
    private[17i32 as usize] = u32::reinterpret(
        (if ((258111u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((153i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[52i32 as usize] = u32::reinterpret(0f32);
    private[18i32 as usize] = u32::reinterpret(
        (if ((262207u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((171i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[53i32 as usize] = u32::reinterpret(0f32);
    private[19i32 as usize] = u32::reinterpret(
        (if ((786495u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((190i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[54i32 as usize] = u32::reinterpret(0f32);
    private[20i32 as usize] = u32::reinterpret(
        (if ((1835071u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((210i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[55i32 as usize] = u32::reinterpret(0f32);
    private[21i32 as usize] = u32::reinterpret(
        (if ((3932223u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((231i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[56i32 as usize] = u32::reinterpret(0f32);
    private[22i32 as usize] = u32::reinterpret(
        (if ((8126527u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((253i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[57i32 as usize] = u32::reinterpret(0f32);
    private[23i32 as usize] = u32::reinterpret(
        (if ((16515135u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((276i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[58i32 as usize] = u32::reinterpret(0f32);
    private[24i32 as usize] = u32::reinterpret(
        (if ((33292351u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((300i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[59i32 as usize] = u32::reinterpret(0f32);
    private[25i32 as usize] = u32::reinterpret(
        (if ((66846783u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((325i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[60i32 as usize] = u32::reinterpret(0f32);
    private[26i32 as usize] = u32::reinterpret(
        (if ((133955647u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((351i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[61i32 as usize] = u32::reinterpret(0f32);
    private[27i32 as usize] = u32::reinterpret(
        (if ((268173375u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((378i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[62i32 as usize] = u32::reinterpret(0f32);
    private[28i32 as usize] = u32::reinterpret(
        (if ((270270527u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((406i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[63i32 as usize] = u32::reinterpret(0f32);
    private[29i32 as usize] = u32::reinterpret(
        (if ((807141439u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((435i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[64i32 as usize] = u32::reinterpret(0f32);
    private[30i32 as usize] = u32::reinterpret(
        (if ((1880883263u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((465i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[65i32 as usize] = u32::reinterpret(0f32);
    private[31i32 as usize] = u32::reinterpret(
        (if ((4028366911u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((496i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[66i32 as usize] = u32::reinterpret(0f32);
    private[32i32 as usize] = u32::reinterpret(
        (if ((4028366911u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((528i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[67i32 as usize] = u32::reinterpret(
        (if ((1u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((528i32 + lane) + 32i32)) as usize])
        } else {
            0f32
        }),
    );
    private[33i32 as usize] = u32::reinterpret(
        (if ((4028366911u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((561i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[68i32 as usize] = u32::reinterpret(
        (if ((3u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((561i32 + lane) + 32i32)) as usize])
        } else {
            0f32
        }),
    );
    private[34i32 as usize] = u32::reinterpret(
        (if ((4028366911u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((595i32 + lane) + 0i32)) as usize])
        } else {
            0f32
        }),
    );
    private[69i32 as usize] = u32::reinterpret(
        (if ((7u32 & bit) != 0u32) {
            f32::reinterpret(storage_0[(A + ((595i32 + lane) + 32i32)) as usize])
        } else {
            0f32
        }),
    );
    sync_cube();
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[11i32 as usize]), (11i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((2047u32 & bit) != 0u32) {
            private[11i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[11i32 as usize]) * inv));
        }
        let mut c10 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (10i32 as u32));
        let mut c9 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (9i32 as u32));
        let mut c8 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (8i32 as u32));
        let mut c7 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (7i32 as u32));
        let mut c6 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (6i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[11i32 as usize]), (0i32 as u32));
        if ((2047u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[6i32 as usize] = u32::reinterpret(fma(
                (-c6),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[6i32 as usize]),
            ));
            private[7i32 as usize] = u32::reinterpret(fma(
                (-c7),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[7i32 as usize]),
            ));
            private[8i32 as usize] = u32::reinterpret(fma(
                (-c8),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[8i32 as usize]),
            ));
            private[9i32 as usize] = u32::reinterpret(fma(
                (-c9),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[9i32 as usize]),
            ));
            private[10i32 as usize] = u32::reinterpret(fma(
                (-c10),
                f32::reinterpret(private[11i32 as usize]),
                f32::reinterpret(private[10i32 as usize]),
            ));
        }
        if (lane == 11i32) {
            private[11i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[17i32 as usize]), (17i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((127039u32 & bit) != 0u32) {
            private[17i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[17i32 as usize]) * inv));
        }
        let mut c16 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (16i32 as u32));
        let mut c15 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (15i32 as u32));
        let mut c14 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (14i32 as u32));
        let mut c13 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (13i32 as u32));
        let mut c12 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (12i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[17i32 as usize]), (0i32 as u32));
        if ((127039u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[12i32 as usize] = u32::reinterpret(fma(
                (-c12),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[12i32 as usize]),
            ));
            private[13i32 as usize] = u32::reinterpret(fma(
                (-c13),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[13i32 as usize]),
            ));
            private[14i32 as usize] = u32::reinterpret(fma(
                (-c14),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[14i32 as usize]),
            ));
            private[15i32 as usize] = u32::reinterpret(fma(
                (-c15),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[15i32 as usize]),
            ));
            private[16i32 as usize] = u32::reinterpret(fma(
                (-c16),
                f32::reinterpret(private[17i32 as usize]),
                f32::reinterpret(private[16i32 as usize]),
            ));
        }
        if (lane == 17i32) {
            private[17i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[27i32 as usize]), (27i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((133955647u32 & bit) != 0u32) {
            private[27i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[27i32 as usize]) * inv));
        }
        let mut c26 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (26i32 as u32));
        let mut c25 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (25i32 as u32));
        let mut c24 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (24i32 as u32));
        let mut c23 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (23i32 as u32));
        let mut c22 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (22i32 as u32));
        let mut c21 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[27i32 as usize]), (0i32 as u32));
        if ((133955647u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
            private[22i32 as usize] = u32::reinterpret(fma(
                (-c22),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[22i32 as usize]),
            ));
            private[23i32 as usize] = u32::reinterpret(fma(
                (-c23),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[23i32 as usize]),
            ));
            private[24i32 as usize] = u32::reinterpret(fma(
                (-c24),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[24i32 as usize]),
            ));
            private[25i32 as usize] = u32::reinterpret(fma(
                (-c25),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[25i32 as usize]),
            ));
            private[26i32 as usize] = u32::reinterpret(fma(
                (-c26),
                f32::reinterpret(private[27i32 as usize]),
                f32::reinterpret(private[26i32 as usize]),
            ));
        }
        if (lane == 27i32) {
            private[27i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[69i32 as usize]), (2i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((4028366911u32 & bit) != 0u32) {
            private[34i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[34i32 as usize]) * inv));
        }
        if ((3u32 & bit) != 0u32) {
            private[69i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[69i32 as usize]) * inv));
        }
        let mut c33 = plane_shuffle(f32::reinterpret(private[69i32 as usize]), (1i32 as u32));
        let mut c32 = plane_shuffle(f32::reinterpret(private[69i32 as usize]), (0i32 as u32));
        let mut c31 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (31i32 as u32));
        let mut c30 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (30i32 as u32));
        let mut c29 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (29i32 as u32));
        let mut c28 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[34i32 as usize]), (0i32 as u32));
        if ((4028366911u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
            private[29i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[29i32 as usize]),
            ));
            private[30i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[30i32 as usize]),
            ));
            private[31i32 as usize] = u32::reinterpret(fma(
                (-c31),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[31i32 as usize]),
            ));
            private[32i32 as usize] = u32::reinterpret(fma(
                (-c32),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[32i32 as usize]),
            ));
            private[33i32 as usize] = u32::reinterpret(fma(
                (-c33),
                f32::reinterpret(private[34i32 as usize]),
                f32::reinterpret(private[33i32 as usize]),
            ));
        }
        if ((3u32 & bit) != 0u32) {
            private[35i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[35i32 as usize]),
            ));
            private[36i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[36i32 as usize]),
            ));
            private[37i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[37i32 as usize]),
            ));
            private[38i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[38i32 as usize]),
            ));
            private[39i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[39i32 as usize]),
            ));
            private[40i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[40i32 as usize]),
            ));
            private[53i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[53i32 as usize]),
            ));
            private[54i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[54i32 as usize]),
            ));
            private[55i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[55i32 as usize]),
            ));
            private[63i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[63i32 as usize]),
            ));
            private[64i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[64i32 as usize]),
            ));
            private[65i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[65i32 as usize]),
            ));
            private[66i32 as usize] = u32::reinterpret(fma(
                (-c31),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[66i32 as usize]),
            ));
            private[67i32 as usize] = u32::reinterpret(fma(
                (-c32),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[67i32 as usize]),
            ));
            private[68i32 as usize] = u32::reinterpret(fma(
                (-c33),
                f32::reinterpret(private[69i32 as usize]),
                f32::reinterpret(private[68i32 as usize]),
            ));
        }
        if (lane == 2i32) {
            private[69i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[10i32 as usize]), (10i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((1023u32 & bit) != 0u32) {
            private[10i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[10i32 as usize]) * inv));
        }
        let mut c9 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (9i32 as u32));
        let mut c8 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (8i32 as u32));
        let mut c7 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (7i32 as u32));
        let mut c6 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (6i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[10i32 as usize]), (0i32 as u32));
        if ((1023u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[6i32 as usize] = u32::reinterpret(fma(
                (-c6),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[6i32 as usize]),
            ));
            private[7i32 as usize] = u32::reinterpret(fma(
                (-c7),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[7i32 as usize]),
            ));
            private[8i32 as usize] = u32::reinterpret(fma(
                (-c8),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[8i32 as usize]),
            ));
            private[9i32 as usize] = u32::reinterpret(fma(
                (-c9),
                f32::reinterpret(private[10i32 as usize]),
                f32::reinterpret(private[9i32 as usize]),
            ));
        }
        if (lane == 10i32) {
            private[10i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[16i32 as usize]), (16i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((61503u32 & bit) != 0u32) {
            private[16i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[16i32 as usize]) * inv));
        }
        let mut c15 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (15i32 as u32));
        let mut c14 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (14i32 as u32));
        let mut c13 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (13i32 as u32));
        let mut c12 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (12i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[16i32 as usize]), (0i32 as u32));
        if ((61503u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[12i32 as usize] = u32::reinterpret(fma(
                (-c12),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[12i32 as usize]),
            ));
            private[13i32 as usize] = u32::reinterpret(fma(
                (-c13),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[13i32 as usize]),
            ));
            private[14i32 as usize] = u32::reinterpret(fma(
                (-c14),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[14i32 as usize]),
            ));
            private[15i32 as usize] = u32::reinterpret(fma(
                (-c15),
                f32::reinterpret(private[16i32 as usize]),
                f32::reinterpret(private[15i32 as usize]),
            ));
        }
        if (lane == 16i32) {
            private[16i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[26i32 as usize]), (26i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((66846783u32 & bit) != 0u32) {
            private[26i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[26i32 as usize]) * inv));
        }
        let mut c25 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (25i32 as u32));
        let mut c24 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (24i32 as u32));
        let mut c23 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (23i32 as u32));
        let mut c22 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (22i32 as u32));
        let mut c21 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[26i32 as usize]), (0i32 as u32));
        if ((66846783u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
            private[22i32 as usize] = u32::reinterpret(fma(
                (-c22),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[22i32 as usize]),
            ));
            private[23i32 as usize] = u32::reinterpret(fma(
                (-c23),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[23i32 as usize]),
            ));
            private[24i32 as usize] = u32::reinterpret(fma(
                (-c24),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[24i32 as usize]),
            ));
            private[25i32 as usize] = u32::reinterpret(fma(
                (-c25),
                f32::reinterpret(private[26i32 as usize]),
                f32::reinterpret(private[25i32 as usize]),
            ));
        }
        if (lane == 26i32) {
            private[26i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[68i32 as usize]), (1i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((4028366911u32 & bit) != 0u32) {
            private[33i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[33i32 as usize]) * inv));
        }
        if ((1u32 & bit) != 0u32) {
            private[68i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[68i32 as usize]) * inv));
        }
        let mut c32 = plane_shuffle(f32::reinterpret(private[68i32 as usize]), (0i32 as u32));
        let mut c31 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (31i32 as u32));
        let mut c30 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (30i32 as u32));
        let mut c29 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (29i32 as u32));
        let mut c28 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[33i32 as usize]), (0i32 as u32));
        if ((4028366911u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
            private[29i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[29i32 as usize]),
            ));
            private[30i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[30i32 as usize]),
            ));
            private[31i32 as usize] = u32::reinterpret(fma(
                (-c31),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[31i32 as usize]),
            ));
            private[32i32 as usize] = u32::reinterpret(fma(
                (-c32),
                f32::reinterpret(private[33i32 as usize]),
                f32::reinterpret(private[32i32 as usize]),
            ));
        }
        if ((1u32 & bit) != 0u32) {
            private[35i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[35i32 as usize]),
            ));
            private[36i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[36i32 as usize]),
            ));
            private[37i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[37i32 as usize]),
            ));
            private[38i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[38i32 as usize]),
            ));
            private[39i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[39i32 as usize]),
            ));
            private[40i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[40i32 as usize]),
            ));
            private[53i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[53i32 as usize]),
            ));
            private[54i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[54i32 as usize]),
            ));
            private[55i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[55i32 as usize]),
            ));
            private[63i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[63i32 as usize]),
            ));
            private[64i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[64i32 as usize]),
            ));
            private[65i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[65i32 as usize]),
            ));
            private[66i32 as usize] = u32::reinterpret(fma(
                (-c31),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[66i32 as usize]),
            ));
            private[67i32 as usize] = u32::reinterpret(fma(
                (-c32),
                f32::reinterpret(private[68i32 as usize]),
                f32::reinterpret(private[67i32 as usize]),
            ));
        }
        if (lane == 1i32) {
            private[68i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[9i32 as usize]), (9i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((511u32 & bit) != 0u32) {
            private[9i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[9i32 as usize]) * inv));
        }
        let mut c8 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (8i32 as u32));
        let mut c7 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (7i32 as u32));
        let mut c6 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (6i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[9i32 as usize]), (0i32 as u32));
        if ((511u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[6i32 as usize] = u32::reinterpret(fma(
                (-c6),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[6i32 as usize]),
            ));
            private[7i32 as usize] = u32::reinterpret(fma(
                (-c7),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[7i32 as usize]),
            ));
            private[8i32 as usize] = u32::reinterpret(fma(
                (-c8),
                f32::reinterpret(private[9i32 as usize]),
                f32::reinterpret(private[8i32 as usize]),
            ));
        }
        if (lane == 9i32) {
            private[9i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[15i32 as usize]), (15i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((28735u32 & bit) != 0u32) {
            private[15i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[15i32 as usize]) * inv));
        }
        let mut c14 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (14i32 as u32));
        let mut c13 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (13i32 as u32));
        let mut c12 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (12i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[15i32 as usize]), (0i32 as u32));
        if ((28735u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[12i32 as usize] = u32::reinterpret(fma(
                (-c12),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[12i32 as usize]),
            ));
            private[13i32 as usize] = u32::reinterpret(fma(
                (-c13),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[13i32 as usize]),
            ));
            private[14i32 as usize] = u32::reinterpret(fma(
                (-c14),
                f32::reinterpret(private[15i32 as usize]),
                f32::reinterpret(private[14i32 as usize]),
            ));
        }
        if (lane == 15i32) {
            private[15i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[25i32 as usize]), (25i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((33292351u32 & bit) != 0u32) {
            private[25i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[25i32 as usize]) * inv));
        }
        let mut c24 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (24i32 as u32));
        let mut c23 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (23i32 as u32));
        let mut c22 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (22i32 as u32));
        let mut c21 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[25i32 as usize]), (0i32 as u32));
        if ((33292351u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
            private[22i32 as usize] = u32::reinterpret(fma(
                (-c22),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[22i32 as usize]),
            ));
            private[23i32 as usize] = u32::reinterpret(fma(
                (-c23),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[23i32 as usize]),
            ));
            private[24i32 as usize] = u32::reinterpret(fma(
                (-c24),
                f32::reinterpret(private[25i32 as usize]),
                f32::reinterpret(private[24i32 as usize]),
            ));
        }
        if (lane == 25i32) {
            private[25i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[67i32 as usize]), (0i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((4028366911u32 & bit) != 0u32) {
            private[32i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[32i32 as usize]) * inv));
        }
        let mut c31 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (31i32 as u32));
        let mut c30 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (30i32 as u32));
        let mut c29 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (29i32 as u32));
        let mut c28 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[32i32 as usize]), (0i32 as u32));
        if ((4028366911u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
            private[29i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[29i32 as usize]),
            ));
            private[30i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[30i32 as usize]),
            ));
            private[31i32 as usize] = u32::reinterpret(fma(
                (-c31),
                f32::reinterpret(private[32i32 as usize]),
                f32::reinterpret(private[31i32 as usize]),
            ));
        }
        if (lane == 0i32) {
            private[67i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[8i32 as usize]), (8i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((255u32 & bit) != 0u32) {
            private[8i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[8i32 as usize]) * inv));
        }
        let mut c7 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (7i32 as u32));
        let mut c6 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (6i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[8i32 as usize]), (0i32 as u32));
        if ((255u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[6i32 as usize] = u32::reinterpret(fma(
                (-c6),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[6i32 as usize]),
            ));
            private[7i32 as usize] = u32::reinterpret(fma(
                (-c7),
                f32::reinterpret(private[8i32 as usize]),
                f32::reinterpret(private[7i32 as usize]),
            ));
        }
        if (lane == 8i32) {
            private[8i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[14i32 as usize]), (14i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((12351u32 & bit) != 0u32) {
            private[14i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[14i32 as usize]) * inv));
        }
        let mut c13 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (13i32 as u32));
        let mut c12 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (12i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[14i32 as usize]), (0i32 as u32));
        if ((12351u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[12i32 as usize] = u32::reinterpret(fma(
                (-c12),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[12i32 as usize]),
            ));
            private[13i32 as usize] = u32::reinterpret(fma(
                (-c13),
                f32::reinterpret(private[14i32 as usize]),
                f32::reinterpret(private[13i32 as usize]),
            ));
        }
        if (lane == 14i32) {
            private[14i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[24i32 as usize]), (24i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((16515135u32 & bit) != 0u32) {
            private[24i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[24i32 as usize]) * inv));
        }
        let mut c23 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (23i32 as u32));
        let mut c22 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (22i32 as u32));
        let mut c21 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[24i32 as usize]), (0i32 as u32));
        if ((16515135u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
            private[22i32 as usize] = u32::reinterpret(fma(
                (-c22),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[22i32 as usize]),
            ));
            private[23i32 as usize] = u32::reinterpret(fma(
                (-c23),
                f32::reinterpret(private[24i32 as usize]),
                f32::reinterpret(private[23i32 as usize]),
            ));
        }
        if (lane == 24i32) {
            private[24i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[31i32 as usize]), (31i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((1880883263u32 & bit) != 0u32) {
            private[31i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[31i32 as usize]) * inv));
        }
        let mut c30 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (30i32 as u32));
        let mut c29 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (29i32 as u32));
        let mut c28 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[31i32 as usize]), (0i32 as u32));
        if ((1880883263u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
            private[29i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[29i32 as usize]),
            ));
            private[30i32 as usize] = u32::reinterpret(fma(
                (-c30),
                f32::reinterpret(private[31i32 as usize]),
                f32::reinterpret(private[30i32 as usize]),
            ));
        }
        if (lane == 31i32) {
            private[31i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[7i32 as usize]), (7i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((127u32 & bit) != 0u32) {
            private[7i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[7i32 as usize]) * inv));
        }
        let mut c6 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (6i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[7i32 as usize]), (0i32 as u32));
        if ((127u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[6i32 as usize] = u32::reinterpret(fma(
                (-c6),
                f32::reinterpret(private[7i32 as usize]),
                f32::reinterpret(private[6i32 as usize]),
            ));
        }
        if (lane == 7i32) {
            private[7i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[13i32 as usize]), (13i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((4159u32 & bit) != 0u32) {
            private[13i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[13i32 as usize]) * inv));
        }
        let mut c12 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (12i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[13i32 as usize]), (0i32 as u32));
        if ((4159u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[12i32 as usize] = u32::reinterpret(fma(
                (-c12),
                f32::reinterpret(private[13i32 as usize]),
                f32::reinterpret(private[12i32 as usize]),
            ));
        }
        if (lane == 13i32) {
            private[13i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[23i32 as usize]), (23i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((8126527u32 & bit) != 0u32) {
            private[23i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[23i32 as usize]) * inv));
        }
        let mut c22 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (22i32 as u32));
        let mut c21 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[23i32 as usize]), (0i32 as u32));
        if ((8126527u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
            private[22i32 as usize] = u32::reinterpret(fma(
                (-c22),
                f32::reinterpret(private[23i32 as usize]),
                f32::reinterpret(private[22i32 as usize]),
            ));
        }
        if (lane == 23i32) {
            private[23i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[30i32 as usize]), (30i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((807141439u32 & bit) != 0u32) {
            private[30i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[30i32 as usize]) * inv));
        }
        let mut c29 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (29i32 as u32));
        let mut c28 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[30i32 as usize]), (0i32 as u32));
        if ((807141439u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
            private[29i32 as usize] = u32::reinterpret(fma(
                (-c29),
                f32::reinterpret(private[30i32 as usize]),
                f32::reinterpret(private[29i32 as usize]),
            ));
        }
        if (lane == 30i32) {
            private[30i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[6i32 as usize]), (6i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((63u32 & bit) != 0u32) {
            private[6i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[6i32 as usize]) * inv));
        }
        let mut c5 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[6i32 as usize]), (0i32 as u32));
        if ((63u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[6i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
        }
        if (lane == 6i32) {
            private[6i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[12i32 as usize]), (12i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((63u32 & bit) != 0u32) {
            private[12i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[12i32 as usize]) * inv));
        }
        let mut c5 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[12i32 as usize]), (0i32 as u32));
        if ((63u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[12i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
        }
        if (lane == 12i32) {
            private[12i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[22i32 as usize]), (22i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((3932223u32 & bit) != 0u32) {
            private[22i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[22i32 as usize]) * inv));
        }
        let mut c21 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (21i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[22i32 as usize]), (0i32 as u32));
        if ((3932223u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[21i32 as usize] = u32::reinterpret(fma(
                (-c21),
                f32::reinterpret(private[22i32 as usize]),
                f32::reinterpret(private[21i32 as usize]),
            ));
        }
        if (lane == 22i32) {
            private[22i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[29i32 as usize]), (29i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((270270527u32 & bit) != 0u32) {
            private[29i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[29i32 as usize]) * inv));
        }
        let mut c28 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (28i32 as u32));
        let mut c20 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[29i32 as usize]), (0i32 as u32));
        if ((270270527u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
            private[28i32 as usize] = u32::reinterpret(fma(
                (-c28),
                f32::reinterpret(private[29i32 as usize]),
                f32::reinterpret(private[28i32 as usize]),
            ));
        }
        if (lane == 29i32) {
            private[29i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[21i32 as usize]), (21i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((1835071u32 & bit) != 0u32) {
            private[21i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[21i32 as usize]) * inv));
        }
        let mut c20 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[21i32 as usize]), (0i32 as u32));
        if ((1835071u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[21i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
        }
        if (lane == 21i32) {
            private[21i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[28i32 as usize]), (28i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((1835071u32 & bit) != 0u32) {
            private[28i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[28i32 as usize]) * inv));
        }
        let mut c20 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (20i32 as u32));
        let mut c19 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[28i32 as usize]), (0i32 as u32));
        if ((1835071u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
            private[20i32 as usize] = u32::reinterpret(fma(
                (-c20),
                f32::reinterpret(private[28i32 as usize]),
                f32::reinterpret(private[20i32 as usize]),
            ));
        }
        if (lane == 28i32) {
            private[28i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[20i32 as usize]), (20i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((786495u32 & bit) != 0u32) {
            private[20i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[20i32 as usize]) * inv));
        }
        let mut c19 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (19i32 as u32));
        let mut c18 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[20i32 as usize]), (0i32 as u32));
        if ((786495u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
            private[19i32 as usize] = u32::reinterpret(fma(
                (-c19),
                f32::reinterpret(private[20i32 as usize]),
                f32::reinterpret(private[19i32 as usize]),
            ));
        }
        if (lane == 20i32) {
            private[20i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[19i32 as usize]), (19i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((262207u32 & bit) != 0u32) {
            private[19i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[19i32 as usize]) * inv));
        }
        let mut c18 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (18i32 as u32));
        let mut c5 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[19i32 as usize]), (0i32 as u32));
        if ((262207u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
            private[18i32 as usize] = u32::reinterpret(fma(
                (-c18),
                f32::reinterpret(private[19i32 as usize]),
                f32::reinterpret(private[18i32 as usize]),
            ));
        }
        if (lane == 19i32) {
            private[19i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[18i32 as usize]), (18i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((63u32 & bit) != 0u32) {
            private[18i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[18i32 as usize]) * inv));
        }
        let mut c5 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (5i32 as u32));
        let mut c4 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[18i32 as usize]), (0i32 as u32));
        if ((63u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
            private[5i32 as usize] = u32::reinterpret(fma(
                (-c5),
                f32::reinterpret(private[18i32 as usize]),
                f32::reinterpret(private[5i32 as usize]),
            ));
        }
        if (lane == 18i32) {
            private[18i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[5i32 as usize]), (5i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((31u32 & bit) != 0u32) {
            private[5i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[5i32 as usize]) * inv));
        }
        let mut c4 = plane_shuffle(f32::reinterpret(private[5i32 as usize]), (4i32 as u32));
        let mut c3 = plane_shuffle(f32::reinterpret(private[5i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[5i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[5i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[5i32 as usize]), (0i32 as u32));
        if ((31u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[5i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[5i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[5i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[5i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
            private[4i32 as usize] = u32::reinterpret(fma(
                (-c4),
                f32::reinterpret(private[5i32 as usize]),
                f32::reinterpret(private[4i32 as usize]),
            ));
        }
        if (lane == 5i32) {
            private[5i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[4i32 as usize]), (4i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((15u32 & bit) != 0u32) {
            private[4i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[4i32 as usize]) * inv));
        }
        let mut c3 = plane_shuffle(f32::reinterpret(private[4i32 as usize]), (3i32 as u32));
        let mut c2 = plane_shuffle(f32::reinterpret(private[4i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[4i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[4i32 as usize]), (0i32 as u32));
        if ((15u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[4i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[4i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[4i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
            private[3i32 as usize] = u32::reinterpret(fma(
                (-c3),
                f32::reinterpret(private[4i32 as usize]),
                f32::reinterpret(private[3i32 as usize]),
            ));
        }
        if (lane == 4i32) {
            private[4i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[3i32 as usize]), (3i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((7u32 & bit) != 0u32) {
            private[3i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[3i32 as usize]) * inv));
        }
        let mut c2 = plane_shuffle(f32::reinterpret(private[3i32 as usize]), (2i32 as u32));
        let mut c1 = plane_shuffle(f32::reinterpret(private[3i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[3i32 as usize]), (0i32 as u32));
        if ((7u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[3i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[3i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
            private[2i32 as usize] = u32::reinterpret(fma(
                (-c2),
                f32::reinterpret(private[3i32 as usize]),
                f32::reinterpret(private[2i32 as usize]),
            ));
        }
        if (lane == 3i32) {
            private[3i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[2i32 as usize]), (2i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((3u32 & bit) != 0u32) {
            private[2i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[2i32 as usize]) * inv));
        }
        let mut c1 = plane_shuffle(f32::reinterpret(private[2i32 as usize]), (1i32 as u32));
        let mut c0 = plane_shuffle(f32::reinterpret(private[2i32 as usize]), (0i32 as u32));
        if ((3u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[2i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
            private[1i32 as usize] = u32::reinterpret(fma(
                (-c1),
                f32::reinterpret(private[2i32 as usize]),
                f32::reinterpret(private[1i32 as usize]),
            ));
        }
        if (lane == 2i32) {
            private[2i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[1i32 as usize]), (1i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if ((1u32 & bit) != 0u32) {
            private[1i32 as usize] =
                u32::reinterpret((f32::reinterpret(private[1i32 as usize]) * inv));
        }
        let mut c0 = plane_shuffle(f32::reinterpret(private[1i32 as usize]), (0i32 as u32));
        if ((1u32 & bit) != 0u32) {
            private[0i32 as usize] = u32::reinterpret(fma(
                (-c0),
                f32::reinterpret(private[1i32 as usize]),
                f32::reinterpret(private[0i32 as usize]),
            ));
        }
        if (lane == 1i32) {
            private[1i32 as usize] = u32::reinterpret(d);
        }
    }
    {
        let mut x = max(
            plane_shuffle(f32::reinterpret(private[0i32 as usize]), (0i32 as u32)),
            1.0e-30f32,
        );
        let mut inv = (1.0f32 / x.sqrt());
        inv = (inv * (1.5f32 - (((0.5f32 * x) * inv) * inv)));
        let mut d = (x * inv);
        if (lane == 0i32) {
            private[0i32 as usize] = u32::reinterpret(d);
        }
    }
    sync_cube();
    if ((lane + 0i32) <= 0i32) {
        storage_0[(L + ((0i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[0i32 as usize]));
    }
    if ((lane + 0i32) <= 1i32) {
        storage_0[(L + ((1i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[1i32 as usize]));
    }
    if ((lane + 0i32) <= 2i32) {
        storage_0[(L + ((3i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[2i32 as usize]));
    }
    if ((lane + 0i32) <= 3i32) {
        storage_0[(L + ((6i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[3i32 as usize]));
    }
    if ((lane + 0i32) <= 4i32) {
        storage_0[(L + ((10i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[4i32 as usize]));
    }
    if ((lane + 0i32) <= 5i32) {
        storage_0[(L + ((15i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[5i32 as usize]));
    }
    if ((lane + 0i32) <= 6i32) {
        storage_0[(L + ((21i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[6i32 as usize]));
    }
    if ((lane + 0i32) <= 7i32) {
        storage_0[(L + ((28i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[7i32 as usize]));
    }
    if ((lane + 0i32) <= 8i32) {
        storage_0[(L + ((36i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[8i32 as usize]));
    }
    if ((lane + 0i32) <= 9i32) {
        storage_0[(L + ((45i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[9i32 as usize]));
    }
    if ((lane + 0i32) <= 10i32) {
        storage_0[(L + ((55i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[10i32 as usize]));
    }
    if ((lane + 0i32) <= 11i32) {
        storage_0[(L + ((66i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[11i32 as usize]));
    }
    if ((lane + 0i32) <= 12i32) {
        storage_0[(L + ((78i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[12i32 as usize]));
    }
    if ((lane + 0i32) <= 13i32) {
        storage_0[(L + ((91i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[13i32 as usize]));
    }
    if ((lane + 0i32) <= 14i32) {
        storage_0[(L + ((105i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[14i32 as usize]));
    }
    if ((lane + 0i32) <= 15i32) {
        storage_0[(L + ((120i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[15i32 as usize]));
    }
    if ((lane + 0i32) <= 16i32) {
        storage_0[(L + ((136i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[16i32 as usize]));
    }
    if ((lane + 0i32) <= 17i32) {
        storage_0[(L + ((153i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[17i32 as usize]));
    }
    if ((lane + 0i32) <= 18i32) {
        storage_0[(L + ((171i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[18i32 as usize]));
    }
    if ((lane + 0i32) <= 19i32) {
        storage_0[(L + ((190i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[19i32 as usize]));
    }
    if ((lane + 0i32) <= 20i32) {
        storage_0[(L + ((210i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[20i32 as usize]));
    }
    if ((lane + 0i32) <= 21i32) {
        storage_0[(L + ((231i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[21i32 as usize]));
    }
    if ((lane + 0i32) <= 22i32) {
        storage_0[(L + ((253i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[22i32 as usize]));
    }
    if ((lane + 0i32) <= 23i32) {
        storage_0[(L + ((276i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[23i32 as usize]));
    }
    if ((lane + 0i32) <= 24i32) {
        storage_0[(L + ((300i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[24i32 as usize]));
    }
    if ((lane + 0i32) <= 25i32) {
        storage_0[(L + ((325i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[25i32 as usize]));
    }
    if ((lane + 0i32) <= 26i32) {
        storage_0[(L + ((351i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[26i32 as usize]));
    }
    if ((lane + 0i32) <= 27i32) {
        storage_0[(L + ((378i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[27i32 as usize]));
    }
    if ((lane + 0i32) <= 28i32) {
        storage_0[(L + ((406i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[28i32 as usize]));
    }
    if ((lane + 0i32) <= 29i32) {
        storage_0[(L + ((435i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[29i32 as usize]));
    }
    if ((lane + 0i32) <= 30i32) {
        storage_0[(L + ((465i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[30i32 as usize]));
    }
    if ((lane + 0i32) <= 31i32) {
        storage_0[(L + ((496i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[31i32 as usize]));
    }
    if ((lane + 0i32) <= 32i32) {
        storage_0[(L + ((528i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[32i32 as usize]));
    }
    if ((lane + 32i32) <= 32i32) {
        storage_0[(L + ((528i32 + lane) + 32i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[67i32 as usize]));
    }
    if ((lane + 0i32) <= 33i32) {
        storage_0[(L + ((561i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[33i32 as usize]));
    }
    if ((lane + 32i32) <= 33i32) {
        storage_0[(L + ((561i32 + lane) + 32i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[68i32 as usize]));
    }
    if ((lane + 0i32) <= 34i32) {
        storage_0[(L + ((595i32 + lane) + 0i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[34i32 as usize]));
    }
    if ((lane + 32i32) <= 34i32) {
        storage_0[(L + ((595i32 + lane) + 32i32)) as usize] =
            u32::reinterpret(f32::reinterpret(private[69i32 as usize]));
    }
    sync_cube();
}

#[cube]
fn integrate_root_0(qpos: i32, qvel: i32, h: f32, gpu_oqpos: &mut [u32], gpu_oqvel: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(17usize);
    let private = private_mem.as_mut_slice();
    {
        let mut k = 0i32;
        while (k < 3i32) {
            gpu_oqpos[(qpos + k) as usize] = u32::reinterpret(
                (f32::reinterpret(gpu_oqpos[(qpos + k) as usize])
                    + (h * f32::reinterpret(gpu_oqvel[(qvel + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
    private[0i32 as usize] = u32::reinterpret(f32::reinterpret(gpu_oqvel[(qvel + 3i32) as usize]));
    private[1i32 as usize] = u32::reinterpret(f32::reinterpret(gpu_oqvel[(qvel + 4i32) as usize]));
    private[2i32 as usize] = u32::reinterpret(f32::reinterpret(gpu_oqvel[(qvel + 5i32) as usize]));
    let mut nw = f32::sqrt(dot3_0(0i32, 0i32, private));
    if (nw > 0f32) {
        let mut ang = (h * nw);
        {
            private[3i32 as usize] = u32::reinterpret(f32::sin((0.5f32 * ang)));
            private[4i32 as usize] = u32::reinterpret(f32::cos((0.5f32 * ang)));
        }
        private[5i32 as usize] = u32::reinterpret(f32::reinterpret(private[4i32 as usize]));
        private[6i32 as usize] = u32::reinterpret(
            ((f32::reinterpret(private[3i32 as usize]) * f32::reinterpret(private[0i32 as usize]))
                / nw),
        );
        private[7i32 as usize] = u32::reinterpret(
            ((f32::reinterpret(private[3i32 as usize]) * f32::reinterpret(private[1i32 as usize]))
                / nw),
        );
        private[8i32 as usize] = u32::reinterpret(
            ((f32::reinterpret(private[3i32 as usize]) * f32::reinterpret(private[2i32 as usize]))
                / nw),
        );
        private[9i32 as usize] =
            u32::reinterpret(f32::reinterpret(gpu_oqpos[(qpos + 3i32) as usize]));
        private[10i32 as usize] =
            u32::reinterpret(f32::reinterpret(gpu_oqpos[(qpos + 4i32) as usize]));
        private[11i32 as usize] =
            u32::reinterpret(f32::reinterpret(gpu_oqpos[(qpos + 5i32) as usize]));
        private[12i32 as usize] =
            u32::reinterpret(f32::reinterpret(gpu_oqpos[(qpos + 6i32) as usize]));
        qmul_1(9i32, 5i32, 13i32, private);
        let mut on = (1.0f32
            / ((((f32::reinterpret(private[13i32 as usize])
                * f32::reinterpret(private[13i32 as usize]))
                + (f32::reinterpret(private[14i32 as usize])
                    * f32::reinterpret(private[14i32 as usize])))
                + (f32::reinterpret(private[15i32 as usize])
                    * f32::reinterpret(private[15i32 as usize])))
                + (f32::reinterpret(private[16i32 as usize])
                    * f32::reinterpret(private[16i32 as usize])))
            .sqrt());
        {
            let mut k = 0i32;
            while (k < 4i32) {
                gpu_oqpos[(qpos + (3i32 + k)) as usize] =
                    u32::reinterpret((f32::reinterpret(private[(13i32 + k) as usize]) * on));
                k = k + 1i32;
            }
        }
    }
}

#[cube]
fn qmul_1(a: i32, b: i32, o: i32, storage_0: &mut [u32]) {
    let mut w = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(storage_0[b as usize]))
        - (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_0[(b + 1i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_0[(b + 2i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(storage_0[(b + 3i32) as usize])));
    let mut x = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(storage_0[(b + 1i32) as usize]))
        + (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_0[b as usize])))
        + (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_0[(b + 3i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(storage_0[(b + 2i32) as usize])));
    let mut y = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(storage_0[(b + 2i32) as usize]))
        - (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_0[(b + 3i32) as usize])))
        + (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_0[b as usize])))
        + (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(storage_0[(b + 1i32) as usize])));
    let mut z = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(storage_0[(b + 3i32) as usize]))
        + (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_0[(b + 2i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_0[(b + 1i32) as usize])))
        + (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(storage_0[b as usize])));
    storage_0[o as usize] = u32::reinterpret(w);
    storage_0[(o + 1i32) as usize] = u32::reinterpret(x);
    storage_0[(o + 2i32) as usize] = u32::reinterpret(y);
    storage_0[(o + 3i32) as usize] = u32::reinterpret(z);
}

#[cube(launch)]
pub fn k_adjoint(
    gpu_tape: &[u32],
    gpu_fric: &[u32],
    gpu_com: &[u32],
    gpu_gq_out: &[u32],
    gpu_gv_out: &[u32],
    gpu_gq_in: &mut [u32],
    gpu_gv_in: &mut [u32],
    gpu_gctrl: &mut [u32],
    gpu_info: &mut [u32],
    gpu_adj_ua: &mut [u32],
    nw: i32,
    nsub: i32,
    model: &[u32],
) {
    let mut private_mem = Array::<u32>::new(2usize);
    let private = private_mem.as_mut_slice();
    let mut shared_mem = Shared::<[u32]>::new_slice(1520usize);
    let shared = shared_mem.as_mut_slice();
    let mut s = (((UNIT_POS_X / (32i32 as u32)) as i32) * 1520i32);
    let mut nw = nw;
    let mut nsub = nsub;
    let mut gbam_out = (if (0i32 != 0i32) { NULL } else { NULL });
    let mut dbg = NULL.runtime();
    let mut ctrl = NULL.runtime();
    private[0i32 as usize] = UNIT_POS_X;
    private[1i32 as usize] = ((CUBE_POS_X * (1i32 as u32)) + (UNIT_POS_X / (32i32 as u32)));
    if (if (private[1i32 as usize] < (nw as u32)) {
        ((UNIT_POS_X & (31i32 as u32)) == (0i32 as u32))
    } else {
        false
    }) {
        let mut u = ((private[1i32 as usize] as i32) * 1023i32);
        shared[(s + ADJ_BODY_V) as usize] = (u + ADJ_DEV_V) as u32;
        shared[(s + ADJ_AADV) as usize] = (u + ADJ_DEV_AADV) as u32;
        shared[(s + ADJ_L) as usize] = (u + ADJ_DEV_L) as u32;
        shared[(s + ADJ_Y) as usize] = (u + ADJ_DEV_Y) as u32;
        shared[(s + ADJ_ABAR) as usize] = (u + ADJ_DEV_ABAR) as u32;
        shared[(s + ADJ_BW) as usize] = (u + ADJ_DEV_BW) as u32;
        shared[(s + ADJ_BAL) as usize] = (u + ADJ_DEV_BAL) as u32;
        shared[(s + ADJ_BA) as usize] = (u + ADJ_DEV_BA) as u32;
        shared[(s + ADJ_BAL2) as usize] = (u + ADJ_DEV_BAL2) as u32;
        shared[(s + ADJ_BA2) as usize] = (u + ADJ_DEV_BA2) as u32;
        shared[(s + ADJ_BWL) as usize] = (u + ADJ_DEV_BWL) as u32;
        shared[(s + ADJ_BVL) as usize] = (u + ADJ_DEV_BVL) as u32;
        shared[(s + ADJ_BWY) as usize] = (u + ADJ_DEV_BWY) as u32;
        shared[(s + ADJ_BVY) as usize] = (u + ADJ_DEV_BVY) as u32;
        shared[(s + ADJ_FB) as usize] = (u + ADJ_DEV_FB) as u32;
        shared[(s + ADJ_TB) as usize] = (u + ADJ_DEV_TB) as u32;
    }
    sync_cube();
    let mut lane = ((private[0i32 as usize] & (31i32 as u32)) as i32);
    let mut w = (private[1i32 as usize] as i32);
    if (w >= nw) {
        terminate!();
    }
    {}
    adj_init_0(s, lane, gpu_adj_ua, shared);
    {
        let mut i = lane;
        while (i < 36i32) {
            shared[((s + ADJ_QBAR) + i) as usize] =
                u32::reinterpret(f32::reinterpret(gpu_gq_out[((w * 36i32) + i) as usize]));
            i = (i + 32i32);
        }
    }
    {
        let mut i = lane;
        while (i < 35i32) {
            shared[((s + ADJ_VBAR) + i) as usize] =
                u32::reinterpret(f32::reinterpret(gpu_gv_out[((w * 35i32) + i) as usize]));
            i = (i + 32i32);
        }
    }
    {
        let mut i = lane;
        while (i < (35i32 - 6i32)) {
            shared[((s + ADJ_UBAR) + i) as usize] = u32::reinterpret(0f32);
            i = (i + 32i32);
        }
    }
    if (lane < 3i32) {
        shared[((s + ADJ_COM) + lane) as usize] =
            u32::reinterpret(f32::reinterpret(gpu_com[((w * 3i32) + lane) as usize]));
    }
    if (lane == 0i32) {
        shared[(s + ADJ_FRIC) as usize] = u32::reinterpret(f32::reinterpret(gpu_fric[w as usize]));
    }
    sync_cube();
    {}
    {
        let mut k = (nsub - 1i32);
        while (k >= 0i32) {
            let mut r = ((w * nsub) + k);
            {
                let temp_1 = (r * 1472i32);
                let temp_2 = (if (dbg != NULL) {
                    (dbg + (r * 3129i32))
                } else {
                    NULL
                });
                let temp_3 = (if (ctrl != NULL) {
                    (ctrl + (w * (35i32 - 6i32)))
                } else {
                    NULL
                });
                adj_substep_0(
                    s, temp_1, lane, temp_2, temp_3, gpu_adj_ua, model, shared, gpu_tape,
                )
            };
            k = k - 1i32;
        }
    }
    {
        let mut i = lane;
        while (i < 36i32) {
            gpu_gq_in[((w * 36i32) + i) as usize] =
                u32::reinterpret(f32::reinterpret(shared[((s + ADJ_QBAR) + i) as usize]));
            i = (i + 32i32);
        }
    }
    {
        let mut i = lane;
        while (i < 35i32) {
            gpu_gv_in[((w * 35i32) + i) as usize] =
                u32::reinterpret(f32::reinterpret(shared[((s + ADJ_VBAR) + i) as usize]));
            i = (i + 32i32);
        }
    }
    {
        let mut i = lane;
        while (i < (35i32 - 6i32)) {
            gpu_gctrl[((w * (35i32 - 6i32)) + i) as usize] =
                u32::reinterpret(f32::reinterpret(shared[((s + ADJ_UBAR) + i) as usize]));
            i = (i + 32i32);
        }
    }
    if (lane == 0i32) {
        gpu_info[w as usize] = (shared[(s + ADJ_FLAGS) as usize] as i32) as u32;
    }
}

#[cube]
fn adj_init_0(s: i32, lane: i32, gpu_adj_ua: &mut [u32], storage_0: &mut [u32]) {
    if (lane == 0i32) {
        storage_0[(s + ADJ_BODY_Q) as usize] = u32::reinterpret(1f32);
        storage_0[((s + ADJ_BODY_Q) + 1i32) as usize] = u32::reinterpret({
            let temp_2 = {
                let temp_1 = 0f32;
                storage_0[((s + ADJ_BODY_Q) + 3i32) as usize] = u32::reinterpret(temp_1);
                temp_1
            };
            storage_0[((s + ADJ_BODY_Q) + 2i32) as usize] = u32::reinterpret(temp_2);
            temp_2
        });
        storage_0[(s + ADJ_FLAGS) as usize] = (0i32) as u32;
    }
    if (lane < 3i32) {
        storage_0[((s + ADJ_X) + lane) as usize] = u32::reinterpret({
            let temp_7 = {
                let temp_6 = {
                    let temp_5 = {
                        let temp_4 = {
                            let temp_3 = 0f32;
                            storage_0[(((s + 1132i32) + ADJ_BODY_A) + lane) as usize] =
                                u32::reinterpret(temp_3);
                            temp_3
                        };
                        storage_0[((s + ADJ_AL) + lane) as usize] = u32::reinterpret(temp_4);
                        temp_4
                    };
                    gpu_adj_ua[((storage_0[(s + ADJ_BODY_V) as usize] as i32) + lane) as usize] =
                        u32::reinterpret(temp_5);
                    temp_5
                };
                storage_0[((s + ADJ_W) + lane) as usize] = u32::reinterpret(temp_6);
                temp_6
            };
            storage_0[((s + ADJ_Z) + lane) as usize] = u32::reinterpret(temp_7);
            temp_7
        });
        storage_0[((s + ADJ_AL2) + lane) as usize] = u32::reinterpret({
            let temp_12 = {
                let temp_11 = {
                    let temp_10 = {
                        let temp_9 = {
                            let temp_8 = 0f32;
                            storage_0[(((s + 1132i32) + ADJ_VY) + lane) as usize] =
                                u32::reinterpret(temp_8);
                            temp_8
                        };
                        storage_0[((s + ADJ_WY) + lane) as usize] = u32::reinterpret(temp_9);
                        temp_9
                    };
                    storage_0[(((s + 1132i32) + ADJ_VL) + lane) as usize] =
                        u32::reinterpret(temp_10);
                    temp_10
                };
                storage_0[((s + ADJ_WL) + lane) as usize] = u32::reinterpret(temp_11);
                temp_11
            };
            storage_0[(((s + 1132i32) + ADJ_A2) + lane) as usize] = u32::reinterpret(temp_12);
            temp_12
        });
    }
}

#[cube]
fn adj_substep_0(
    s: i32,
    rec: i32,
    lane: i32,
    dbg: i32,
    ctrl: i32,
    gpu_adj_ua: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &[u32],
) {
    {
        let mut i = lane;
        while (i < 36i32) {
            storage_0[((s + ADJ_Q) + i) as usize] =
                u32::reinterpret(f32::reinterpret(storage_1[((rec + 44i32) + i) as usize]));
            i = (i + 32i32);
        }
    }
    {
        let mut i = lane;
        while (i < 35i32) {
            let mut a = f32::reinterpret(storage_1[((rec + 115i32) + i) as usize]);
            let mut aadv = f32::reinterpret(storage_1[((rec + 150i32) + i) as usize]);
            storage_0[((s + ADJ_V) + i) as usize] =
                u32::reinterpret(f32::reinterpret(storage_1[((rec + 80i32) + i) as usize]));
            storage_0[((s + ADJ_A) + i) as usize] = u32::reinterpret(a);
            gpu_adj_ua[((storage_0[(s + ADJ_AADV) as usize] as i32) + i) as usize] =
                u32::reinterpret(aadv);
            storage_0[((s + ADJ_AT) + i) as usize] = u32::reinterpret((a - aadv));
            i = (i + 32i32);
        }
    }
    if (lane < ((35i32 + 31i32) / 32i32)) {
        storage_0[((s + ADJ_CLAMP) + lane) as usize] =
            u32::reinterpret(f32::reinterpret(storage_1[((rec + 4i32) + lane) as usize]));
    }
    if (lane < ((192i32 + 31i32) / 32i32)) {
        storage_0[((s + ADJ_ZONE) + lane) as usize] =
            u32::reinterpret(f32::reinterpret(storage_1[((rec + 6i32) + lane) as usize]));
    }
    {
        let mut i = lane;
        while (i < ((64i32 + 1i32) / 2i32)) {
            storage_0[((s + ADJ_CON) + i) as usize] =
                u32::reinterpret(f32::reinterpret(storage_1[((rec + 12i32) + i) as usize]));
            i = (i + 32i32);
        }
    }
    if (lane == 0i32) {
        let mut hd = u32::reinterpret(f32::reinterpret(storage_1[rec as usize]));
        storage_0[(s + ADJ_HDR) as usize] = (hd as i32) as u32;
        storage_0[(s + ADJ_FLAGS) as usize] = ((storage_0[(s + ADJ_FLAGS) as usize] as i32)
            | (u32::reinterpret(f32::reinterpret(storage_1[(rec + 1i32) as usize])) as i32))
            as u32;
    }
    sync_cube();
    {}
    adj_poses_0(s, lane, gpu_adj_ua, model, storage_0);
    {}
    adj_integrator_0(s, lane, gpu_adj_ua, model, storage_0);
    {}
    adj_solves_0(s, rec, lane, gpu_adj_ua, model, storage_0, storage_1);
    {}
    {
        let temp_1 = (s + ADJ_LAM);
        let temp_2 = (s + ADJ_NY);
        adj_tree_down_0(s, temp_1, temp_2, lane, gpu_adj_ua, model, storage_0)
    };
    {}
    adj_limits_0(s, lane, NULL, model, storage_0);
    adj_contacts_0(s, lane, NULL, gpu_adj_ua, model, storage_0);
    {
        let temp_3 = (s + ADJ_LAM);
        let temp_4 = (s + ADJ_NY);
        adj_tree_up_0(s, temp_3, temp_4, lane, gpu_adj_ua, model, storage_0)
    };
    {}
    adj_compose_0(s, lane, model, storage_0);
    {}
}

#[cube]
fn adj_poses_0(s: i32, lane: i32, gpu_adj_ua: &mut [u32], model: &[u32], storage_0: &mut [u32]) {
    let mut b = lane;
    let mut d = (if (b < 31i32) {
        (model[(TABLE_DEPTH + b) as usize] as i32)
    } else {
        (-1i32)
    });
    let mut p = (if (b < 31i32) {
        (model[(TABLE_PARENT + b) as usize] as i32)
    } else {
        0i32
    });
    {
        let mut L = 1i32;
        while (L <= 11i32) {
            if (d == L) {
                {
                    let temp_1 = ((s + ADJ_BODY_Q) + (p * 4i32));
                    let temp_2 = ((s + ADJ_X) + (p * 3i32));
                    let temp_3 = ((s + ADJ_W) + (p * 3i32));
                    let temp_4 = ((storage_0[(s + ADJ_BODY_V) as usize] as i32) + (p * 3i32));
                    let temp_5 = ((s + ADJ_AL) + (p * 3i32));
                    let temp_6 = (((s + 1132i32) + ADJ_BODY_A) + (p * 3i32));
                    let temp_7 = (s + ADJ_Q);
                    let temp_8 = (s + ADJ_V);
                    let temp_9 = (s + ADJ_A);
                    let temp_10 = ((s + ADJ_BODY_Q) + (b * 4i32));
                    let temp_11 = ((s + ADJ_X) + (b * 3i32));
                    let temp_12 = ((s + ADJ_W) + (b * 3i32));
                    let temp_13 = ((storage_0[(s + ADJ_BODY_V) as usize] as i32) + (b * 3i32));
                    let temp_14 = ((s + ADJ_AL) + (b * 3i32));
                    let temp_15 = (((s + 1132i32) + ADJ_BODY_A) + (b * 3i32));
                    fwd_body_1(
                        b, temp_1, temp_2, temp_3, temp_4, temp_5, temp_6, temp_7, temp_8, temp_9,
                        temp_10, temp_11, temp_12, temp_13, temp_14, temp_15, gpu_adj_ua, model,
                        storage_0,
                    )
                };
            }
            sync_cube();
            L = L + 1i32;
        }
    }
}

#[cube]
fn fwd_body_1(
    b: i32,
    Qp: i32,
    Xp: i32,
    Wp: i32,
    Vp: i32,
    ALp: i32,
    Ap: i32,
    qpos: i32,
    qvel: i32,
    qacc: i32,
    Q: i32,
    X: i32,
    W: i32,
    V: i32,
    AL: i32,
    A: i32,
    gpu_adj_ua: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(8usize);
    let private = private_mem.as_mut_slice();
    let mut c_returned = false;
    if (b == 1i32) {
        let mut n = (1.0f32
            / fma(
                f32::reinterpret(storage_0[(qpos + 6i32) as usize]),
                f32::reinterpret(storage_0[(qpos + 6i32) as usize]),
                fma(
                    f32::reinterpret(storage_0[(qpos + 5i32) as usize]),
                    f32::reinterpret(storage_0[(qpos + 5i32) as usize]),
                    fma(
                        f32::reinterpret(storage_0[(qpos + 3i32) as usize]),
                        f32::reinterpret(storage_0[(qpos + 3i32) as usize]),
                        (f32::reinterpret(storage_0[(qpos + 4i32) as usize])
                            * f32::reinterpret(storage_0[(qpos + 4i32) as usize])),
                    ),
                ),
            )
            .sqrt());
        {
            let mut k = 0i32;
            while (k < 4i32) {
                storage_0[(Q + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(qpos + (3i32 + k)) as usize]) * n),
                );
                k = k + 1i32;
            }
        }
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_0[(X + k) as usize] =
                    u32::reinterpret(f32::reinterpret(storage_0[(qpos + k) as usize]));
                gpu_adj_ua[(V + k) as usize] =
                    u32::reinterpret(f32::reinterpret(storage_0[(qvel + k) as usize]));
                storage_0[(A + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(qacc + k) as usize])
                        - f32::reinterpret(model[(TABLE_GRAV + k) as usize])),
                );
                k = k + 1i32;
            }
        }
        {
            let temp_1 = (qvel + 3i32);
            qrot_rn_4(Q, temp_1, W, storage_0)
        };
        {
            let temp_2 = (qacc + 3i32);
            qrot_rn_4(Q, temp_2, AL, storage_0)
        };
        c_returned = true;
    }
    if !c_returned {
        {
            let temp_3 = (TABLE_QUAT + (4i32 * b));
            let temp_4 = (TABLE_POS + (3i32 * b));
            fwd_hinge_pos_0(Qp, Xp, temp_3, temp_4, 0i32, X, model, storage_0, private)
        };
        let mut ang = f32::reinterpret(
            storage_0[(qpos + (model[(TABLE_QADR + b) as usize] as i32)) as usize],
        );
        let mut qd = f32::reinterpret(
            storage_0[(qvel + (model[(TABLE_DADR + b) as usize] as i32)) as usize],
        );
        let mut qdd = f32::reinterpret(
            storage_0[(qacc + (model[(TABLE_DADR + b) as usize] as i32)) as usize],
        );
        {
            let temp_5 = (TABLE_AXIS + (3i32 * b));
            fwd_hinge_rot_0(ang, temp_5, 4i32, model, private)
        };
        {
            let temp_6 = (TABLE_AXIS + (3i32 * b));
            fwd_hinge_rest_1(
                0i32, 4i32, temp_6, qd, qdd, Xp, Wp, Vp, ALp, Ap, Q, X, W, V, AL, A, gpu_adj_ua,
                model, private, storage_0,
            )
        };
    }
}

#[cube]
fn qrot_rn_4(q: i32, v: i32, o: i32, storage_0: &mut [u32]) {
    let mut tx = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 2i32) as usize]),
            f32::reinterpret(storage_0[(v + 2i32) as usize]),
            (-(f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_0[(v + 1i32) as usize]))),
        ));
    let mut ty = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 3i32) as usize]),
            f32::reinterpret(storage_0[v as usize]),
            (-(f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_0[(v + 2i32) as usize]))),
        ));
    let mut tz = (2f32
        * fma(
            f32::reinterpret(storage_0[(q + 1i32) as usize]),
            f32::reinterpret(storage_0[(v + 1i32) as usize]),
            (-(f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_0[v as usize]))),
        ));
    storage_0[o as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 3i32) as usize])),
        ty,
        fma(
            f32::reinterpret(storage_0[(q + 2i32) as usize]),
            tz,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                tx,
                f32::reinterpret(storage_0[v as usize]),
            ),
        ),
    ));
    storage_0[(o + 1i32) as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 1i32) as usize])),
        tz,
        fma(
            f32::reinterpret(storage_0[(q + 3i32) as usize]),
            tx,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                ty,
                f32::reinterpret(storage_0[(v + 1i32) as usize]),
            ),
        ),
    ));
    storage_0[(o + 2i32) as usize] = u32::reinterpret(fma(
        (-f32::reinterpret(storage_0[(q + 2i32) as usize])),
        tx,
        fma(
            f32::reinterpret(storage_0[(q + 1i32) as usize]),
            ty,
            fma(
                f32::reinterpret(storage_0[q as usize]),
                tz,
                f32::reinterpret(storage_0[(v + 2i32) as usize]),
            ),
        ),
    ));
}

#[cube]
fn fwd_hinge_rest_1(
    q0: i32,
    ha: i32,
    ax: i32,
    qd: f32,
    qdd: f32,
    Xp: i32,
    Wp: i32,
    Vp: i32,
    ALp: i32,
    Ap: i32,
    Q: i32,
    X: i32,
    W: i32,
    V: i32,
    AL: i32,
    A: i32,
    gpu_adj_ua: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(18usize);
    let private = private_mem.as_mut_slice();
    qmul_rn_1(q0, ha, Q, storage_0, storage_1);
    qrot_rn_1(Q, ax, 0i32, model, storage_1, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(6i32 + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[(X + k) as usize])
                    - f32::reinterpret(storage_1[(Xp + k) as usize])),
            );
            private[(3i32 + k) as usize] =
                u32::reinterpret((f32::reinterpret(private[k as usize]) * qd));
            storage_1[(W + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[(Wp + k) as usize])
                    + f32::reinterpret(private[(3i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_rn_0(Wp, 6i32, 9i32, storage_1, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            gpu_adj_ua[(V + k) as usize] = u32::reinterpret(
                (f32::reinterpret(gpu_adj_ua[(Vp + k) as usize])
                    + f32::reinterpret(private[(9i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_rn_0(Wp, 3i32, 9i32, storage_1, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(AL + k) as usize] = u32::reinterpret(
                (fma(
                    f32::reinterpret(private[k as usize]),
                    qdd,
                    f32::reinterpret(storage_1[(ALp + k) as usize]),
                ) + f32::reinterpret(private[(9i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_rn_0(ALp, 6i32, 9i32, storage_1, private);
    cross_rn_0(Wp, 6i32, 15i32, storage_1, private);
    cross_rn_0(Wp, 15i32, 12i32, storage_1, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(A + k) as usize] = u32::reinterpret(
                ((f32::reinterpret(storage_1[(Ap + k) as usize])
                    + f32::reinterpret(private[(9i32 + k) as usize]))
                    + f32::reinterpret(private[(12i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn adj_integrator_0(
    s: i32,
    lane: i32,
    gpu_adj_ua: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(10usize);
    let private = private_mem.as_mut_slice();
    let mut h = f32::reinterpret(model[TABLE_MISC as usize]);
    {
        let mut i = lane;
        while (i < 35i32) {
            if (i < 3i32) {
                storage_0[((s + ADJ_VBAR) + i) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[((s + ADJ_VBAR) + i) as usize])
                        + (h * f32::reinterpret(storage_0[((s + ADJ_QBAR) + i) as usize]))),
                );
            } else {
                if (i >= 6i32) {
                    storage_0[((s + ADJ_VBAR) + i) as usize] = u32::reinterpret(
                        (f32::reinterpret(storage_0[((s + ADJ_VBAR) + i) as usize])
                            + (h * f32::reinterpret(
                                storage_0[((s + ADJ_QBAR) + (i + 1i32)) as usize],
                            ))),
                    );
                }
            }
            i = (i + 32i32);
        }
    }
    if (lane == 0i32) {
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[k as usize] = u32::reinterpret(fma(
                    h,
                    f32::reinterpret(
                        gpu_adj_ua
                            [((storage_0[(s + ADJ_AADV) as usize] as i32) + (3i32 + k)) as usize],
                    ),
                    f32::reinterpret(storage_0[((s + ADJ_V) + (3i32 + k)) as usize]),
                ));
                k = k + 1i32;
            }
        }
        {
            let temp_1 = ((s + ADJ_Q) + 3i32);
            let temp_2 = ((s + ADJ_QBAR) + 3i32);
            quat_integrate_vjp_0(temp_1, 0i32, h, temp_2, 3i32, 7i32, storage_0, private)
        };
        {
            let mut k = 0i32;
            while (k < 4i32) {
                storage_0[((s + ADJ_QBAR) + (3i32 + k)) as usize] =
                    u32::reinterpret(f32::reinterpret(private[(3i32 + k) as usize]));
                k = k + 1i32;
            }
        }
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_0[((s + ADJ_VBAR) + (3i32 + k)) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[((s + ADJ_VBAR) + (3i32 + k)) as usize])
                        + f32::reinterpret(private[(7i32 + k) as usize])),
                );
                k = k + 1i32;
            }
        }
    }
    sync_cube();
    {
        let mut i = lane;
        while (i < 35i32) {
            gpu_adj_ua[((storage_0[(s + ADJ_ABAR) as usize] as i32) + i) as usize] =
                u32::reinterpret((h * f32::reinterpret(storage_0[((s + ADJ_VBAR) + i) as usize])));
            i = (i + 32i32);
        }
    }
    sync_cube();
}

#[cube]
fn quat_integrate_vjp_0(
    q: i32,
    w: i32,
    h: f32,
    g: i32,
    qbar: i32,
    wbar: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(32usize);
    let private = private_mem.as_mut_slice();
    let mut c_returned = false;
    let mut nq2 = dot4_0(q, q, storage_0);
    if (nq2 == 0f32) {
        {
            let mut k = 0i32;
            while (k < 4i32) {
                storage_1[(qbar + k) as usize] = u32::reinterpret(0f32);
                k = k + 1i32;
            }
        }
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_1[(wbar + k) as usize] = u32::reinterpret(0f32);
                k = k + 1i32;
            }
        }
        c_returned = true;
    }
    if !c_returned {
        let mut hh = (0.5f32 * h);
        let mut x = (hh * f32::sqrt(dot3_0(w, w, storage_1)));
        let mut sc = adj_sinc_0(x);
        let mut sh = (hh * sc);
        let mut nq = f32::sqrt(nq2);
        private[0i32 as usize] = u32::reinterpret(f32::cos(x));
        private[1i32 as usize] = u32::reinterpret((sh * f32::reinterpret(storage_1[w as usize])));
        private[2i32 as usize] =
            u32::reinterpret((sh * f32::reinterpret(storage_1[(w + 1i32) as usize])));
        private[3i32 as usize] =
            u32::reinterpret((sh * f32::reinterpret(storage_1[(w + 2i32) as usize])));
        {
            let mut k = 0i32;
            while (k < 4i32) {
                private[(4i32 + k) as usize] =
                    u32::reinterpret((f32::reinterpret(storage_0[(q + k) as usize]) / nq));
                k = k + 1i32;
            }
        }
        qmul_1(4i32, 0i32, 8i32, private);
        let mut nu = f32::sqrt(dot4_0(8i32, 8i32, private));
        let mut od = 0f32;
        {
            let mut k = 0i32;
            while (k < 4i32) {
                od = (od
                    + ((f32::reinterpret(private[(8i32 + k) as usize]) / nu)
                        * f32::reinterpret(storage_0[(g + k) as usize])));
                k = k + 1i32;
            }
        }
        {
            let mut k = 0i32;
            while (k < 4i32) {
                private[(12i32 + k) as usize] = u32::reinterpret(
                    ((f32::reinterpret(storage_0[(g + k) as usize])
                        - ((f32::reinterpret(private[(8i32 + k) as usize]) / nu) * od))
                        / nu),
                );
                k = k + 1i32;
            }
        }
        private[24i32 as usize] = u32::reinterpret(f32::reinterpret(private[0i32 as usize]));
        private[25i32 as usize] = u32::reinterpret((-f32::reinterpret(private[1i32 as usize])));
        private[26i32 as usize] = u32::reinterpret((-f32::reinterpret(private[2i32 as usize])));
        private[27i32 as usize] = u32::reinterpret((-f32::reinterpret(private[3i32 as usize])));
        private[28i32 as usize] = u32::reinterpret(f32::reinterpret(private[4i32 as usize]));
        private[29i32 as usize] = u32::reinterpret((-f32::reinterpret(private[5i32 as usize])));
        private[30i32 as usize] = u32::reinterpret((-f32::reinterpret(private[6i32 as usize])));
        private[31i32 as usize] = u32::reinterpret((-f32::reinterpret(private[7i32 as usize])));
        qmul_1(12i32, 24i32, 16i32, private);
        qmul_1(28i32, 12i32, 20i32, private);
        let mut qd = dot4_0(4i32, 16i32, private);
        {
            let mut k = 0i32;
            while (k < 4i32) {
                storage_1[(qbar + k) as usize] = u32::reinterpret(
                    ((f32::reinterpret(private[(16i32 + k) as usize])
                        - (f32::reinterpret(private[(4i32 + k) as usize]) * qd))
                        / nq),
                );
                k = k + 1i32;
            }
        }
        let mut coef = ((hh * hh)
            * (((-f32::reinterpret(private[20i32 as usize])) * sc)
                + ((hh * dot3_1(w, 21i32, storage_1, private)) * adj_dsinc_x_0(x))));
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_1[(wbar + k) as usize] = u32::reinterpret(
                    ((sh * f32::reinterpret(private[(20i32 + (1i32 + k)) as usize]))
                        + (coef * f32::reinterpret(storage_1[(w + k) as usize]))),
                );
                k = k + 1i32;
            }
        }
    }
}

#[cube]
fn dot4_0(a: i32, b: i32, storage_0: &mut [u32]) -> f32 {
    ((((f32::reinterpret(storage_0[a as usize]) * f32::reinterpret(storage_0[b as usize]))
        + (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_0[(b + 1i32) as usize])))
        + (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_0[(b + 2i32) as usize])))
        + (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(storage_0[(b + 3i32) as usize])))
}

#[cube]
fn adj_sinc_0(x: f32) -> f32 {
    (if ((x * x) < 9.99999974e-5f32) {
        (1f32 - ((x * x) / 6f32))
    } else {
        (f32::sin(x) / x)
    })
}

#[cube]
fn adj_dsinc_x_0(x: f32) -> f32 {
    (if ((x * x) < 9.99999974e-5f32) {
        (((-1f32) / 3f32) + ((x * x) / 30f32))
    } else {
        (((x * f32::cos(x)) - f32::sin(x)) / ((x * x) * x))
    })
}

#[cube]
fn adj_solves_0(
    s: i32,
    rec: i32,
    lane: i32,
    gpu_adj_ua: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &[u32],
) {
    let mut h = f32::reinterpret(model[TABLE_MISC as usize]);
    {
        let mut e = lane;
        while (e < ((35i32 * (35i32 + 1i32)) / 2i32)) {
            gpu_adj_ua[((storage_0[(s + ADJ_L) as usize] as i32) + e) as usize] =
                u32::reinterpret(f32::reinterpret(storage_1[((rec + 832i32) + e) as usize]));
            e = (e + 32i32);
        }
    }
    {
        let mut i = lane;
        while (i < 35i32) {
            gpu_adj_ua[((storage_0[(s + ADJ_Y) as usize] as i32) + i) as usize] =
                u32::reinterpret(f32::reinterpret(
                    gpu_adj_ua[((storage_0[(s + ADJ_ABAR) as usize] as i32) + i) as usize],
                ));
            i = (i + 32i32);
        }
    }
    {
        let temp_1 = (storage_0[(s + ADJ_L) as usize] as i32);
        let temp_2 = (storage_0[(s + ADJ_Y) as usize] as i32);
        chol_tree_solve_1(temp_1, temp_2, lane, gpu_adj_ua)
    };
    {
        let mut i = lane;
        while (i < 35i32) {
            gpu_adj_ua[((storage_0[(s + ADJ_ABAR) as usize] as i32) + i) as usize] =
                u32::reinterpret(
                    (f32::reinterpret(
                        gpu_adj_ua[((storage_0[(s + ADJ_ABAR) as usize] as i32) + i) as usize],
                    ) - ((h * f32::reinterpret(model[(TABLE_KV + i) as usize]))
                        * f32::reinterpret(
                            gpu_adj_ua[((storage_0[(s + ADJ_Y) as usize] as i32) + i) as usize],
                        ))),
                );
            storage_0[((s + ADJ_NY) + i) as usize] = u32::reinterpret(
                (-f32::reinterpret(
                    gpu_adj_ua[((storage_0[(s + ADJ_Y) as usize] as i32) + i) as usize],
                )),
            );
            i = (i + 32i32);
        }
    }
    sync_cube();
    {}
    {
        let mut e = lane;
        while (e < ((35i32 * (35i32 + 1i32)) / 2i32)) {
            gpu_adj_ua[((storage_0[(s + ADJ_L) as usize] as i32) + e) as usize] =
                u32::reinterpret(f32::reinterpret(storage_1[((rec + 192i32) + e) as usize]));
            e = (e + 32i32);
        }
    }
    {
        let mut i = lane;
        while (i < 35i32) {
            storage_0[((s + ADJ_LAM) + i) as usize] = u32::reinterpret(f32::reinterpret(
                gpu_adj_ua[((storage_0[(s + ADJ_ABAR) as usize] as i32) + i) as usize],
            ));
            i = (i + 32i32);
        }
    }
    {
        let temp_3 = (storage_0[(s + ADJ_L) as usize] as i32);
        let temp_4 = (s + ADJ_LAM);
        tri_solve_packed_0(temp_3, temp_4, lane, gpu_adj_ua, storage_0)
    };
}

#[cube]
fn chol_tree_solve_1(L: i32, b: i32, lane: i32, gpu_adj_ua: &mut [u32]) {
    sync_cube();
    let mut bit = (1u32 << (lane as u32));
    let mut y0 = (if ((lane + 0i32) < 35i32) {
        f32::reinterpret(gpu_adj_ua[(b + (lane + 0i32)) as usize])
    } else {
        0f32
    });
    let mut iv0 = (if ((lane + 0i32) < 35i32) {
        (1f32
            / f32::reinterpret(
                gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + (lane + 0i32)))
                    as usize],
            ))
    } else {
        0f32
    });
    let mut y1 = (if ((lane + 32i32) < 35i32) {
        f32::reinterpret(gpu_adj_ua[(b + (lane + 32i32)) as usize])
    } else {
        0f32
    });
    let mut iv1 = (if ((lane + 32i32) < 35i32) {
        (1f32
            / f32::reinterpret(
                gpu_adj_ua[(L
                    + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + (lane + 32i32)))
                    as usize],
            ))
    } else {
        0f32
    });
    {
        let mut z = plane_shuffle((y0 * iv0), (11i32 as u32));
        if (lane == 11i32) {
            y0 = z;
        }
        if ((2047u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((66i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (17i32 as u32));
        if (lane == 17i32) {
            y0 = z;
        }
        if ((127039u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((153i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (27i32 as u32));
        if (lane == 27i32) {
            y0 = z;
        }
        if ((133955647u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((378i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y1 * iv1), (2i32 as u32));
        if (lane == 2i32) {
            y1 = z;
        }
        if ((4028366911u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((595i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
        if ((3u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((595i32 + lane) + 32i32)) as usize])),
                z,
                y1,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (10i32 as u32));
        if (lane == 10i32) {
            y0 = z;
        }
        if ((1023u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((55i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (16i32 as u32));
        if (lane == 16i32) {
            y0 = z;
        }
        if ((61503u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((136i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (26i32 as u32));
        if (lane == 26i32) {
            y0 = z;
        }
        if ((66846783u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((351i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y1 * iv1), (1i32 as u32));
        if (lane == 1i32) {
            y1 = z;
        }
        if ((4028366911u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((561i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
        if ((1u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((561i32 + lane) + 32i32)) as usize])),
                z,
                y1,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (9i32 as u32));
        if (lane == 9i32) {
            y0 = z;
        }
        if ((511u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((45i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (15i32 as u32));
        if (lane == 15i32) {
            y0 = z;
        }
        if ((28735u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((120i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (25i32 as u32));
        if (lane == 25i32) {
            y0 = z;
        }
        if ((33292351u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((325i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y1 * iv1), (0i32 as u32));
        if (lane == 0i32) {
            y1 = z;
        }
        if ((4028366911u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((528i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (8i32 as u32));
        if (lane == 8i32) {
            y0 = z;
        }
        if ((255u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((36i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (14i32 as u32));
        if (lane == 14i32) {
            y0 = z;
        }
        if ((12351u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((105i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (24i32 as u32));
        if (lane == 24i32) {
            y0 = z;
        }
        if ((16515135u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((300i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (31i32 as u32));
        if (lane == 31i32) {
            y0 = z;
        }
        if ((1880883263u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((496i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (7i32 as u32));
        if (lane == 7i32) {
            y0 = z;
        }
        if ((127u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((28i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (13i32 as u32));
        if (lane == 13i32) {
            y0 = z;
        }
        if ((4159u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((91i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (23i32 as u32));
        if (lane == 23i32) {
            y0 = z;
        }
        if ((8126527u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((276i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (30i32 as u32));
        if (lane == 30i32) {
            y0 = z;
        }
        if ((807141439u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((465i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (6i32 as u32));
        if (lane == 6i32) {
            y0 = z;
        }
        if ((63u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((21i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (12i32 as u32));
        if (lane == 12i32) {
            y0 = z;
        }
        if ((63u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((78i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (22i32 as u32));
        if (lane == 22i32) {
            y0 = z;
        }
        if ((3932223u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((253i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (29i32 as u32));
        if (lane == 29i32) {
            y0 = z;
        }
        if ((270270527u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((435i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (21i32 as u32));
        if (lane == 21i32) {
            y0 = z;
        }
        if ((1835071u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((231i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (28i32 as u32));
        if (lane == 28i32) {
            y0 = z;
        }
        if ((1835071u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((406i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (20i32 as u32));
        if (lane == 20i32) {
            y0 = z;
        }
        if ((786495u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((210i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (19i32 as u32));
        if (lane == 19i32) {
            y0 = z;
        }
        if ((262207u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((190i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (18i32 as u32));
        if (lane == 18i32) {
            y0 = z;
        }
        if ((63u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((171i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (5i32 as u32));
        if (lane == 5i32) {
            y0 = z;
        }
        if ((31u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((15i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (4i32 as u32));
        if (lane == 4i32) {
            y0 = z;
        }
        if ((15u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((10i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (3i32 as u32));
        if (lane == 3i32) {
            y0 = z;
        }
        if ((7u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((6i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (2i32 as u32));
        if (lane == 2i32) {
            y0 = z;
        }
        if ((3u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((3i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (1i32 as u32));
        if (lane == 1i32) {
            y0 = z;
        }
        if ((1u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(gpu_adj_ua[(L + ((1i32 + lane) + 0i32)) as usize])),
                z,
                y0,
            );
        }
    }
    {
        let mut z = plane_shuffle((y0 * iv0), (0i32 as u32));
        if (lane == 0i32) {
            y0 = z;
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (0i32 as u32));
        if (lane == 0i32) {
            y0 = x;
        }
        if ((4294967294u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 0i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 0i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (1i32 as u32));
        if (lane == 1i32) {
            y0 = x;
        }
        if ((4294967292u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 1i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 1i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (2i32 as u32));
        if (lane == 2i32) {
            y0 = x;
        }
        if ((4294967288u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 2i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 2i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (3i32 as u32));
        if (lane == 3i32) {
            y0 = x;
        }
        if ((4294967280u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 3i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 3i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (4i32 as u32));
        if (lane == 4i32) {
            y0 = x;
        }
        if ((4294967264u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 4i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 4i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (5i32 as u32));
        if (lane == 5i32) {
            y0 = x;
        }
        if ((4294967232u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 5i32)) as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 5i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (6i32 as u32));
        if (lane == 6i32) {
            y0 = x;
        }
        if ((3968u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 6i32)) as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (12i32 as u32));
        if (lane == 12i32) {
            y0 = x;
        }
        if ((253952u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 12i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (18i32 as u32));
        if (lane == 18i32) {
            y0 = x;
        }
        if ((4294443008u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 18i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 18i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (7i32 as u32));
        if (lane == 7i32) {
            y0 = x;
        }
        if ((3840u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 7i32)) as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (13i32 as u32));
        if (lane == 13i32) {
            y0 = x;
        }
        if ((245760u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 13i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (19i32 as u32));
        if (lane == 19i32) {
            y0 = x;
        }
        if ((4293918720u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 19i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 19i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (8i32 as u32));
        if (lane == 8i32) {
            y0 = x;
        }
        if ((3584u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 8i32)) as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (14i32 as u32));
        if (lane == 14i32) {
            y0 = x;
        }
        if ((229376u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 14i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (20i32 as u32));
        if (lane == 20i32) {
            y0 = x;
        }
        if ((4292870144u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 20i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 20i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (9i32 as u32));
        if (lane == 9i32) {
            y0 = x;
        }
        if ((3072u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua
                        [(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 9i32)) as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (15i32 as u32));
        if (lane == 15i32) {
            y0 = x;
        }
        if ((196608u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 15i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (21i32 as u32));
        if (lane == 21i32) {
            y0 = x;
        }
        if ((264241152u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 21i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (28i32 as u32));
        if (lane == 28i32) {
            y0 = x;
        }
        if ((3758096384u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 28i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 28i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (10i32 as u32));
        if (lane == 10i32) {
            y0 = x;
        }
        if ((2048u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 10i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (16i32 as u32));
        if (lane == 16i32) {
            y0 = x;
        }
        if ((131072u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 16i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (22i32 as u32));
        if (lane == 22i32) {
            y0 = x;
        }
        if ((260046848u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 22i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (29i32 as u32));
        if (lane == 29i32) {
            y0 = x;
        }
        if ((3221225472u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 29i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 29i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (11i32 as u32));
        if (lane == 11i32) {
            y0 = x;
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (17i32 as u32));
        if (lane == 17i32) {
            y0 = x;
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (23i32 as u32));
        if (lane == 23i32) {
            y0 = x;
        }
        if ((251658240u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 23i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (30i32 as u32));
        if (lane == 30i32) {
            y0 = x;
        }
        if ((2147483648u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 30i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 30i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (24i32 as u32));
        if (lane == 24i32) {
            y0 = x;
        }
        if ((234881024u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 24i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (31i32 as u32));
        if (lane == 31i32) {
            y0 = x;
        }
        if ((7u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 31i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (25i32 as u32));
        if (lane == 25i32) {
            y0 = x;
        }
        if ((201326592u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 25i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y1 * iv1), (0i32 as u32));
        if (lane == 0i32) {
            y1 = x;
        }
        if ((6u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 32i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (26i32 as u32));
        if (lane == 26i32) {
            y0 = x;
        }
        if ((134217728u32 & bit) != 0u32) {
            y0 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 0i32) * ((lane + 0i32) + 1i32)) / 2i32) + 26i32))
                        as usize],
                )),
                x,
                y0,
            );
        }
    }
    {
        let mut x = plane_shuffle((y1 * iv1), (1i32 as u32));
        if (lane == 1i32) {
            y1 = x;
        }
        if ((4u32 & bit) != 0u32) {
            y1 = fma(
                (-f32::reinterpret(
                    gpu_adj_ua[(L + ((((lane + 32i32) * ((lane + 32i32) + 1i32)) / 2i32) + 33i32))
                        as usize],
                )),
                x,
                y1,
            );
        }
    }
    {
        let mut x = plane_shuffle((y0 * iv0), (27i32 as u32));
        if (lane == 27i32) {
            y0 = x;
        }
    }
    {
        let mut x = plane_shuffle((y1 * iv1), (2i32 as u32));
        if (lane == 2i32) {
            y1 = x;
        }
    }
    sync_cube();
    if ((lane + 0i32) < 35i32) {
        gpu_adj_ua[(b + (lane + 0i32)) as usize] = u32::reinterpret(y0);
    }
    if ((lane + 32i32) < 35i32) {
        gpu_adj_ua[(b + (lane + 32i32)) as usize] = u32::reinterpret(y1);
    }
    sync_cube();
}

#[cube]
fn tri_solve_packed_0(L: i32, b: i32, lane: i32, gpu_adj_ua: &mut [u32], storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(19usize);
    let private = private_mem.as_mut_slice();
    let mut r = lane;
    let mut r1 = min((32i32 + lane), (35i32 - 1i32));
    let mut tr = (((r * (r + 1i32)) / 2i32) + 0i32);
    let mut tr1 = (((r1 * (r1 + 1i32)) / 2i32) + 0i32);
    sync_cube();
    let mut y = f32::reinterpret(storage_0[(b + r) as usize]);
    let mut y1 = f32::reinterpret(storage_0[(b + r1) as usize]);
    {
        let mut kb = 0i32;
        while (kb < 32i32) {
            {
                let mut j = 0i32;
                while (j < 8i32) {
                    private[j as usize] = u32::reinterpret(plane_shuffle(y, ((kb + j) as u32)));
                    j = j + 1i32;
                }
            }
            {
                let mut j = 0i32;
                while (j < 8i32) {
                    let mut u = f32::reinterpret(private[j as usize]);
                    {
                        let mut i = 0i32;
                        while (i < j) {
                            u = (u
                                - (f32::reinterpret(
                                    gpu_adj_ua[(L
                                        + ((((kb + j) * ((kb + j) + 1i32)) / 2i32) + (kb + i)))
                                        as usize],
                                ) * f32::reinterpret(private[i as usize])));
                            i = i + 1i32;
                        }
                    }
                    let mut d = f32::reinterpret(
                        gpu_adj_ua
                            [(L + ((((kb + j) * ((kb + j) + 1i32)) / 2i32) + (kb + j))) as usize],
                    );
                    private[j as usize] = u32::reinterpret({
                        let temp_1 = rcp_step_0(d);
                        div_fast_0(u, d, temp_1)
                    });
                    j = j + 1i32;
                }
            }
            {
                let mut j = 0i32;
                while (j < 8i32) {
                    y = (if (r >= (kb + 8i32)) {
                        (y - (f32::reinterpret(gpu_adj_ua[(L + (tr + min((kb + j), r))) as usize])
                            * f32::reinterpret(private[j as usize])))
                    } else {
                        (if (r == (kb + j)) {
                            f32::reinterpret(private[j as usize])
                        } else {
                            y
                        })
                    });
                    y1 = (y1
                        - (f32::reinterpret(gpu_adj_ua[(L + ((tr1 + kb) + j)) as usize])
                            * f32::reinterpret(private[j as usize])));
                    j = j + 1i32;
                }
            }
            kb = (kb + 8i32);
        }
    }
    {
        let mut t = 0i32;
        while (t < (35i32 - 32i32)) {
            let mut u = plane_shuffle(y1, (t as u32));
            {
                let mut i = 0i32;
                while (i < t) {
                    u = (u
                        - (f32::reinterpret(
                            gpu_adj_ua[(L
                                + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + (32i32 + i)))
                                as usize],
                        ) * f32::reinterpret(private[(8i32 + i) as usize])));
                    i = i + 1i32;
                }
            }
            let mut d = f32::reinterpret(
                gpu_adj_ua
                    [(L + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + (32i32 + t))) as usize],
            );
            private[(8i32 + t) as usize] = u32::reinterpret({
                let temp_2 = rcp_step_0(d);
                div_fast_0(u, d, temp_2)
            });
            t = t + 1i32;
        }
    }
    {
        let mut t = ((35i32 - 32i32) - 1i32).runtime();
        while (t >= 0i32) {
            let mut u = f32::reinterpret(private[(8i32 + t) as usize]);
            {
                let mut i = ((35i32 - 32i32) - 1i32).runtime();
                while (i > t) {
                    u = (u
                        - (f32::reinterpret(
                            gpu_adj_ua[(L
                                + ((((32i32 + i) * ((32i32 + i) + 1i32)) / 2i32) + (32i32 + t)))
                                as usize],
                        ) * f32::reinterpret(private[(8i32 + i) as usize])));
                    i = i - 1i32;
                }
            }
            let mut d = f32::reinterpret(
                gpu_adj_ua
                    [(L + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + (32i32 + t))) as usize],
            );
            private[(8i32 + t) as usize] = u32::reinterpret({
                let temp_3 = rcp_step_0(d);
                div_fast_0(u, d, temp_3)
            });
            t = t - 1i32;
        }
    }
    {
        let mut t = ((35i32 - 32i32) - 1i32).runtime();
        while (t >= 0i32) {
            y = (y
                - (f32::reinterpret(
                    gpu_adj_ua[(L + ((((32i32 + t) * ((32i32 + t) + 1i32)) / 2i32) + r)) as usize],
                ) * f32::reinterpret(private[(8i32 + t) as usize])));
            t = t - 1i32;
        }
    }
    {
        let mut kb = 24i32;
        while (kb >= 0i32) {
            {
                let mut j = 0i32;
                while (j < 8i32) {
                    private[(11i32 + j) as usize] =
                        u32::reinterpret(plane_shuffle(y, ((kb + j) as u32)));
                    j = j + 1i32;
                }
            }
            {
                let mut j = 7i32;
                while (j >= 0i32) {
                    let mut u = f32::reinterpret(private[(11i32 + j) as usize]);
                    {
                        let mut i = 7i32;
                        while (i > j) {
                            u = (u
                                - (f32::reinterpret(
                                    gpu_adj_ua[(L
                                        + ((((kb + i) * ((kb + i) + 1i32)) / 2i32) + (kb + j)))
                                        as usize],
                                ) * f32::reinterpret(private[(11i32 + i) as usize])));
                            i = i - 1i32;
                        }
                    }
                    let mut d = f32::reinterpret(
                        gpu_adj_ua
                            [(L + ((((kb + j) * ((kb + j) + 1i32)) / 2i32) + (kb + j))) as usize],
                    );
                    private[(11i32 + j) as usize] = u32::reinterpret({
                        let temp_4 = rcp_step_0(d);
                        div_fast_0(u, d, temp_4)
                    });
                    j = j - 1i32;
                }
            }
            {
                let mut j = 7i32;
                while (j >= 0i32) {
                    y = (if (r < kb) {
                        (y - (f32::reinterpret(
                            gpu_adj_ua[(L
                                + ((((kb + j) * ((kb + j) + 1i32)) / 2i32) + min(r, (kb + j))))
                                as usize],
                        ) * f32::reinterpret(private[(11i32 + j) as usize])))
                    } else {
                        (if (r == (kb + j)) {
                            f32::reinterpret(private[(11i32 + j) as usize])
                        } else {
                            y
                        })
                    });
                    j = j - 1i32;
                }
            }
            kb = (kb - 8i32);
        }
    }
    sync_cube();
    storage_0[(b + r) as usize] = u32::reinterpret(y);
    if (lane == 0i32) {
        {
            let mut t = 0i32;
            while (t < (35i32 - 32i32)) {
                storage_0[(b + (32i32 + t)) as usize] =
                    u32::reinterpret(f32::reinterpret(private[(8i32 + t) as usize]));
                t = t + 1i32;
            }
        }
    }
    sync_cube();
}

#[cube]
fn rcp_step_0(d: f32) -> f32 {
    let mut r = 0f32;
    r = (1f32 / d);
    fma(r, fma((-d), r, 1f32), r)
}

#[cube]
fn div_fast_0(y: f32, d: f32, r2: f32) -> f32 {
    let mut q = fma(y, r2, 0f32);
    fma(r2, fma((-d), q, y), q)
}

#[cube]
fn adj_tree_down_0(
    s: i32,
    lam: i32,
    ny: i32,
    lane: i32,
    gpu_adj_ua: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut b = lane;
    let mut d = (if (b < 31i32) {
        (model[(TABLE_DEPTH + b) as usize] as i32)
    } else {
        (-1i32)
    });
    let mut p = (if (b < 31i32) {
        (model[(TABLE_PARENT + b) as usize] as i32)
    } else {
        0i32
    });
    let mut i = (if (if (b >= 2i32) { (b < 31i32) } else { false }) {
        (model[(TABLE_DADR + b) as usize] as i32)
    } else {
        0i32
    });
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(
                (if (b < 31i32) {
                    (f32::reinterpret(storage_0[(((s + ADJ_X) + (b * 3i32)) + k) as usize])
                        - f32::reinterpret(storage_0[(((s + ADJ_X) + (p * 3i32)) + k) as usize]))
                } else {
                    0f32
                }),
            );
            k = k + 1i32;
        }
    }
    let mut sa = f32::reinterpret(storage_0[((s + ADJ_AT) + i) as usize]);
    let mut sl = f32::reinterpret(storage_0[(lam + i) as usize]);
    let mut sy = f32::reinterpret(storage_0[(ny + i) as usize]);
    {
        let mut L = 1i32;
        while (L <= 11i32) {
            if (d == L) {
                if (b >= 2i32) {
                    {
                        let temp_1 = ((s + ADJ_BODY_Q) + (b * 4i32));
                        let temp_2 = (TABLE_AXIS + (3i32 * b));
                        let temp_3 = ((s + ADJ_Z) + (b * 3i32));
                        qrot_4(temp_1, temp_2, temp_3, model, storage_0)
                    };
                }
                {
                    let temp_4 = ((s + ADJ_BODY_Q) + (b * 4i32));
                    let temp_5 = ((s + ADJ_Z) + (b * 3i32));
                    let temp_6 = ((s + ADJ_AL2) + (p * 3i32));
                    let temp_7 = (((s + 1132i32) + ADJ_A2) + (p * 3i32));
                    let temp_8 = (s + ADJ_AT);
                    let temp_9 = ((s + ADJ_AL2) + (b * 3i32));
                    let temp_10 = (((s + 1132i32) + ADJ_A2) + (b * 3i32));
                    adj_twist_0(
                        b, temp_4, temp_5, 0i32, temp_6, temp_7, temp_8, sa, temp_9, temp_10,
                        storage_0, private,
                    )
                };
                {
                    let temp_11 = ((s + ADJ_BODY_Q) + (b * 4i32));
                    let temp_12 = ((s + ADJ_Z) + (b * 3i32));
                    let temp_13 = ((s + ADJ_WL) + (p * 3i32));
                    let temp_14 = (((s + 1132i32) + ADJ_VL) + (p * 3i32));
                    let temp_15 = ((s + ADJ_WL) + (b * 3i32));
                    let temp_16 = (((s + 1132i32) + ADJ_VL) + (b * 3i32));
                    adj_twist_0(
                        b, temp_11, temp_12, 0i32, temp_13, temp_14, lam, sl, temp_15, temp_16,
                        storage_0, private,
                    )
                };
                {
                    let temp_17 = ((s + ADJ_BODY_Q) + (b * 4i32));
                    let temp_18 = ((s + ADJ_Z) + (b * 3i32));
                    let temp_19 = ((s + ADJ_WY) + (p * 3i32));
                    let temp_20 = (((s + 1132i32) + ADJ_VY) + (p * 3i32));
                    let temp_21 = ((s + ADJ_WY) + (b * 3i32));
                    let temp_22 = (((s + 1132i32) + ADJ_VY) + (b * 3i32));
                    adj_twist_0(
                        b, temp_17, temp_18, 0i32, temp_19, temp_20, ny, sy, temp_21, temp_22,
                        storage_0, private,
                    )
                };
            }
            sync_cube();
            L = L + 1i32;
        }
    }
    if (if (b >= 1i32) { (b < 31i32) } else { false }) {
        {
            let temp_23 = (s + ADJ_COM);
            body_ipos_0(b, temp_23, 3i32, model, storage_0, private)
        };
        {
            let temp_24 = ((s + ADJ_BODY_Q) + (b * 4i32));
            let temp_25 = ((s + ADJ_W) + (b * 3i32));
            let temp_26 = ((s + ADJ_AL) + (b * 3i32));
            let temp_27 = (((s + 1132i32) + ADJ_BODY_A) + (b * 3i32));
            let temp_28 = ((s + ADJ_AL2) + (b * 3i32));
            let temp_29 = (((s + 1132i32) + ADJ_A2) + (b * 3i32));
            let temp_30 = ((s + ADJ_WL) + (b * 3i32));
            let temp_31 = (((s + 1132i32) + ADJ_VL) + (b * 3i32));
            let temp_32 = ((s + ADJ_WY) + (b * 3i32));
            let temp_33 = (((s + 1132i32) + ADJ_VY) + (b * 3i32));
            let temp_34 = ((storage_0[(s + ADJ_BW) as usize] as i32) + (b * 3i32));
            let temp_35 = ((storage_0[(s + ADJ_BAL) as usize] as i32) + (b * 3i32));
            let temp_36 = ((storage_0[(s + ADJ_BA) as usize] as i32) + (b * 3i32));
            let temp_37 = ((storage_0[(s + ADJ_BAL2) as usize] as i32) + (b * 3i32));
            let temp_38 = ((storage_0[(s + ADJ_BA2) as usize] as i32) + (b * 3i32));
            let temp_39 = ((storage_0[(s + ADJ_BWL) as usize] as i32) + (b * 3i32));
            let temp_40 = ((storage_0[(s + ADJ_BVL) as usize] as i32) + (b * 3i32));
            let temp_41 = ((storage_0[(s + ADJ_BWY) as usize] as i32) + (b * 3i32));
            let temp_42 = ((storage_0[(s + ADJ_BVY) as usize] as i32) + (b * 3i32));
            let temp_43 = ((storage_0[(s + ADJ_TB) as usize] as i32) + (b * 3i32));
            body_local_vjp_0(
                b, temp_24, 3i32, temp_25, temp_26, temp_27, temp_28, temp_29, temp_30, temp_31,
                temp_32, temp_33, temp_34, temp_35, temp_36, temp_37, temp_38, temp_39, temp_40,
                temp_41, temp_42, temp_43, gpu_adj_ua, model, storage_0, private,
            )
        };
        {
            let mut k = 0i32;
            while (k < 3i32) {
                gpu_adj_ua
                    [(((storage_0[(s + ADJ_FB) as usize] as i32) + (b * 3i32)) + k) as usize] =
                    u32::reinterpret(0f32);
                k = k + 1i32;
            }
        }
    }
    sync_cube();
    {
        let mut i = lane;
        while (i < 35i32) {
            storage_0[(((s + 1132i32) + ADJ_PQ) + i) as usize] = u32::reinterpret(0f32);
            storage_0[(((s + 1132i32) + ADJ_PV) + i) as usize] = u32::reinterpret(0f32);
            i = (i + 32i32);
        }
    }
    sync_cube();
}

#[cube]
fn adj_twist_0(
    b: i32,
    Q: i32,
    z: i32,
    r: i32,
    Wp: i32,
    Vp: i32,
    s: i32,
    sb: f32,
    W: i32,
    V: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    let mut c_returned = false;
    if (b == 1i32) {
        {
            let temp_1 = (s + 3i32);
            qrot_2(Q, temp_1, W, storage_0)
        };
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_0[(V + k) as usize] =
                    u32::reinterpret(f32::reinterpret(storage_0[(s + k) as usize]));
                k = k + 1i32;
            }
        }
        c_returned = true;
    }
    if !c_returned {
        cross_4(Wp, r, 0i32, storage_0, storage_1, private);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_0[(W + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(Wp + k) as usize])
                        + (f32::reinterpret(storage_0[(z + k) as usize]) * sb)),
                );
                storage_0[(V + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(Vp + k) as usize])
                        + f32::reinterpret(private[k as usize])),
                );
                k = k + 1i32;
            }
        }
    }
}

#[cube]
fn cross_4(
    a: i32,
    b: i32,
    o: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) {
    storage_2[o as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_1[(b + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 2i32) as usize])
                * f32::reinterpret(storage_1[(b + 1i32) as usize]))),
    );
    storage_2[(o + 1i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_1[b as usize]))
            - (f32::reinterpret(storage_0[a as usize])
                * f32::reinterpret(storage_1[(b + 2i32) as usize]))),
    );
    storage_2[(o + 2i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[a as usize])
            * f32::reinterpret(storage_1[(b + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 1i32) as usize])
                * f32::reinterpret(storage_1[b as usize]))),
    );
}

#[cube]
fn body_local_vjp_0(
    b: i32,
    Q: i32,
    ipos: i32,
    W: i32,
    AL: i32,
    A: i32,
    AL2: i32,
    A2: i32,
    Wl: i32,
    Vl: i32,
    Wy: i32,
    Vy: i32,
    bW: i32,
    bAL: i32,
    bA: i32,
    bAL2: i32,
    bA2: i32,
    bWl: i32,
    bVl: i32,
    bWy: i32,
    bVy: i32,
    tb: i32,
    gpu_adj_ua: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(61usize);
    let private = private_mem.as_mut_slice();
    qrot_1(Q, ipos, 0i32, storage_0, storage_1, private);
    {
        let temp_1 = (TABLE_IQUAT + (4i32 * b));
        qmul_0(Q, temp_1, 3i32, model, storage_0, private)
    };
    let mut d = (TABLE_INERT + (3i32 * b));
    let mut m = f32::reinterpret(model[(TABLE_MASS + b) as usize]);
    inert_mul_0(3i32, d, W, 16i32, model, private, storage_0);
    inert_mul_0(3i32, d, AL, 19i32, model, private, storage_0);
    inert_mul_0(3i32, d, AL2, 22i32, model, private, storage_0);
    inert_mul_0(3i32, d, Wl, 25i32, model, private, storage_0);
    inert_mul_0(3i32, d, Wy, 28i32, model, private, storage_0);
    cross_2(Wl, W, 31i32, storage_0, private);
    inert_mul_1(3i32, d, 31i32, 34i32, model, private);
    cross_0(W, 0i32, 37i32, storage_0, private);
    cross_0(W, 37i32, 40i32, storage_0, private);
    cross_0(AL, 0i32, 7i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(43i32 + k) as usize] = u32::reinterpret(
                (m * ((f32::reinterpret(storage_0[(A + k) as usize])
                    + f32::reinterpret(private[(7i32 + k) as usize]))
                    + f32::reinterpret(private[(40i32 + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
    cross_0(AL2, 0i32, 7i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(46i32 + k) as usize] = u32::reinterpret(
                (m * (f32::reinterpret(storage_0[(A2 + k) as usize])
                    + f32::reinterpret(private[(7i32 + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
    cross_0(W, 16i32, 7i32, storage_0, private);
    cross_3(0i32, 43i32, 10i32, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            gpu_adj_ua[(bVl + k) as usize] =
                u32::reinterpret(f32::reinterpret(private[(43i32 + k) as usize]));
            gpu_adj_ua[(bWl + k) as usize] = u32::reinterpret(
                ((f32::reinterpret(private[(19i32 + k) as usize])
                    + f32::reinterpret(private[(7i32 + k) as usize]))
                    + f32::reinterpret(private[(10i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_3(0i32, 46i32, 10i32, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            gpu_adj_ua[(bVy + k) as usize] =
                u32::reinterpret(f32::reinterpret(private[(46i32 + k) as usize]));
            gpu_adj_ua[(bWy + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(22i32 + k) as usize])
                    + f32::reinterpret(private[(10i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_0(Wl, 0i32, 7i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(49i32 + k) as usize] = u32::reinterpret(
                (m * (f32::reinterpret(storage_0[(Vl + k) as usize])
                    + f32::reinterpret(private[(7i32 + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
    cross_3(0i32, 49i32, 7i32, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            gpu_adj_ua[(bA + k) as usize] =
                u32::reinterpret(f32::reinterpret(private[(49i32 + k) as usize]));
            gpu_adj_ua[(bAL + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(7i32 + k) as usize])
                    + f32::reinterpret(private[(25i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_1(49i32, W, 52i32, private, storage_0);
    cross_3(37i32, 49i32, 7i32, private);
    cross_3(0i32, 52i32, 10i32, private);
    cross_1(16i32, Wl, 13i32, private, storage_0);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            gpu_adj_ua[(bW + k) as usize] = u32::reinterpret(
                (((f32::reinterpret(private[(7i32 + k) as usize])
                    + f32::reinterpret(private[(10i32 + k) as usize]))
                    + f32::reinterpret(private[(13i32 + k) as usize]))
                    + f32::reinterpret(private[(34i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_1(43i32, Wl, 7i32, private, storage_0);
    cross_1(49i32, AL, 10i32, private, storage_0);
    cross_1(52i32, W, 13i32, private, storage_0);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(55i32 + k) as usize] = u32::reinterpret(
                ((f32::reinterpret(private[(7i32 + k) as usize])
                    + f32::reinterpret(private[(10i32 + k) as usize]))
                    + f32::reinterpret(private[(13i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_1(19i32, Wl, 7i32, private, storage_0);
    cross_0(AL, 25i32, 10i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(58i32 + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(7i32 + k) as usize])
                    - f32::reinterpret(private[(10i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_3(16i32, 31i32, 7i32, private);
    cross_0(W, 34i32, 10i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(58i32 + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(58i32 + k) as usize])
                    + (f32::reinterpret(private[(7i32 + k) as usize])
                        - f32::reinterpret(private[(10i32 + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
    cross_0(Wy, 0i32, 7i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(49i32 + k) as usize] = u32::reinterpret(
                (m * (f32::reinterpret(storage_0[(Vy + k) as usize])
                    + f32::reinterpret(private[(7i32 + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
    cross_3(0i32, 49i32, 7i32, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            gpu_adj_ua[(bA2 + k) as usize] =
                u32::reinterpret(f32::reinterpret(private[(49i32 + k) as usize]));
            gpu_adj_ua[(bAL2 + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(7i32 + k) as usize])
                    + f32::reinterpret(private[(28i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_1(46i32, Wy, 7i32, private, storage_0);
    cross_1(49i32, AL2, 10i32, private, storage_0);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(55i32 + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(55i32 + k) as usize])
                    + (f32::reinterpret(private[(7i32 + k) as usize])
                        + f32::reinterpret(private[(10i32 + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
    cross_1(22i32, Wy, 7i32, private, storage_0);
    cross_0(AL2, 28i32, 10i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(58i32 + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(58i32 + k) as usize])
                    + (f32::reinterpret(private[(7i32 + k) as usize])
                        - f32::reinterpret(private[(10i32 + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
    cross_3(0i32, 55i32, 7i32, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            gpu_adj_ua[(tb + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(58i32 + k) as usize])
                    + f32::reinterpret(private[(7i32 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn inert_mul_0(
    qi: i32,
    d: i32,
    x: i32,
    o: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    qrot_inv_2(qi, x, 0i32, storage_0, storage_1, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(
                (f32::reinterpret(private[k as usize]) * f32::reinterpret(model[(d + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    qrot_3(qi, 0i32, o, storage_0, private);
}

#[cube]
fn qrot_inv_2(
    q: i32,
    v: i32,
    o: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(4usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(f32::reinterpret(storage_0[q as usize]));
    private[1i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 1i32) as usize])));
    private[2i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 2i32) as usize])));
    private[3i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 3i32) as usize])));
    qrot_1(0i32, v, o, private, storage_1, storage_2);
}

#[cube]
fn inert_mul_1(qi: i32, d: i32, x: i32, o: i32, model: &[u32], storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    qrot_inv_1(qi, x, 0i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(
                (f32::reinterpret(private[k as usize]) * f32::reinterpret(model[(d + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    qrot_3(qi, 0i32, o, storage_0, private);
}

#[cube]
fn adj_limits_0(s: i32, lane: i32, dbg_in: i32, model: &[u32], storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(10usize);
    let private = private_mem.as_mut_slice();
    let mut dbg = NULL.runtime();
    let mut below = ((1u32 << (lane as u32)) - 1u32);
    let mut nl = 0i32;
    {
        let mut i0 = 0i32;
        while (i0 < 35i32) {
            let mut i = min((i0 + lane), (35i32 - 1i32));
            {
                let temp_1 = f32::reinterpret(storage_0[((s + ADJ_Q) + (i + 1i32)) as usize]);
                limit_dists_0(i, temp_1, 0i32, 1i32, model, private)
            };
            let mut on = (if (if (if ((i0 + lane) < 35i32) {
                (i >= 6i32)
            } else {
                false
            }) {
                (f32::reinterpret(model[(TABLE_JLIM + i) as usize]) != 0f32)
            } else {
                false
            }) {
                (min(
                    f32::reinterpret(private[0i32 as usize]),
                    f32::reinterpret(private[1i32 as usize]),
                ) < 0f32)
            } else {
                false
            });
            let mut bal = ballot(on);
            if on {
                let mut r = (nl + __popc((bal & below)));
                let mut pos = min(
                    f32::reinterpret(private[0i32 as usize]),
                    f32::reinterpret(private[1i32 as usize]),
                );
                let mut sg = (if (f32::reinterpret(private[0i32 as usize])
                    < f32::reinterpret(private[1i32 as usize]))
                {
                    1f32
                } else {
                    (-1f32)
                });
                let mut act = (((storage_0[((s + ADJ_ZONE) + (r >> 5i32)) as usize]
                    >> ((r & 31i32) as u32))
                    & 1u32)
                    != 0u32);
                {
                    let temp_2 = f32::reinterpret(model[(TABLE_DINVW + i) as usize]);
                    adj_row_impedance_0(
                        TABLE_JSOLREF,
                        TABLE_JSOLIMP,
                        pos,
                        temp_2,
                        2i32,
                        model,
                        private,
                    )
                };
                let mut k = f32::reinterpret(private[2i32 as usize]);
                let mut b = f32::reinterpret(private[3i32 as usize]);
                let mut imp = f32::reinterpret(private[4i32 as usize]);
                let mut dimp = f32::reinterpret(private[5i32 as usize]);
                let mut D = f32::reinterpret(private[6i32 as usize]);
                let mut dD = f32::reinterpret(private[7i32 as usize]);
                if act {
                    {
                        let temp_3 = f32::reinterpret(storage_0[((s + ADJ_A) + i) as usize]);
                        let temp_4 = f32::reinterpret(storage_0[((s + ADJ_V) + i) as usize]);
                        let temp_5 = f32::reinterpret(storage_0[((s + ADJ_LAM) + i) as usize]);
                        limit_row_vjp_0(
                            sg, pos, temp_3, temp_4, temp_5, k, b, imp, dimp, D, dD, 8i32, 9i32,
                            private,
                        )
                    };
                    storage_0[(((s + 1132i32) + ADJ_PQ) + i) as usize] = u32::reinterpret(
                        (f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PQ) + i) as usize])
                            + f32::reinterpret(private[8i32 as usize])),
                    );
                    storage_0[(((s + 1132i32) + ADJ_PV) + i) as usize] = u32::reinterpret(
                        (f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PV) + i) as usize])
                            + f32::reinterpret(private[9i32 as usize])),
                    );
                }
            }
            nl = (nl + __popc(bal));
            i0 = (i0 + 32i32);
        }
    }
    if (if (lane == 0i32) {
        (nl != (((((storage_0[(s + ADJ_HDR) as usize] as i32) as u32) >> (16i32 as u32)) & 255u32)
            as i32))
    } else {
        false
    }) {
        storage_0[(s + ADJ_FLAGS) as usize] =
            ((storage_0[(s + ADJ_FLAGS) as usize] as i32) | (8192u32 as i32)) as u32;
    }
    sync_cube();
    {}
    {}
}

#[cube]
fn adj_row_impedance_0(
    solref: i32,
    solimp: i32,
    pos: f32,
    invw: f32,
    out: i32,
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(5usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(f32::reinterpret(model[solimp as usize]));
    private[1i32 as usize] = u32::reinterpret(f32::reinterpret(model[(solimp + 1i32) as usize]));
    private[2i32 as usize] = u32::reinterpret(f32::reinterpret(model[(solimp + 2i32) as usize]));
    private[3i32 as usize] = u32::reinterpret(f32::reinterpret(model[(solimp + 3i32) as usize]));
    private[4i32 as usize] = u32::reinterpret(2f32);
    {
        let temp_1 = f32::reinterpret(model[TABLE_MISC as usize]);
        let temp_2 = (out + 1i32);
        let temp_3 = (out + 2i32);
        let temp_4 = (out + 3i32);
        kbimp_d_0(
            solref, 0i32, pos, temp_1, out, temp_2, temp_3, temp_4, model, private, storage_0,
        )
    };
    {
        let temp_5 = f32::reinterpret(storage_0[(out + 2i32) as usize]);
        let temp_6 = f32::reinterpret(storage_0[(out + 3i32) as usize]);
        let temp_7 = (out + 4i32);
        let temp_8 = (out + 5i32);
        efc_D_d_0(invw, temp_5, temp_6, temp_7, temp_8, storage_0)
    };
}

#[cube]
fn kbimp_d_0(
    solref: i32,
    solimp: i32,
    pos: f32,
    h: f32,
    k: i32,
    b: i32,
    imp: i32,
    dimp: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    kbimp_1(
        solref, solimp, pos, h, k, b, imp, model, storage_0, storage_1,
    );
    let mut dmin = min(
        max(
            f32::reinterpret(storage_0[solimp as usize]),
            9.99999974e-5f32,
        ),
        0.999899983f32,
    );
    let mut dmax = min(
        max(
            f32::reinterpret(storage_0[(solimp + 1i32) as usize]),
            9.99999974e-5f32,
        ),
        0.999899983f32,
    );
    let mut width = max(
        1.0e-15f32,
        f32::reinterpret(storage_0[(solimp + 2i32) as usize]),
    );
    let mut mid = min(
        max(
            f32::reinterpret(storage_0[(solimp + 3i32) as usize]),
            9.99999974e-5f32,
        ),
        0.999899983f32,
    );
    let mut power = max(1f32, f32::reinterpret(storage_0[(solimp + 4i32) as usize]));
    let mut x = (f32::abs(pos) / width);
    let mut d = 0f32;
    if (if (if (!(if (dmin == dmax) {
        true
    } else {
        (f32::reinterpret(storage_0[(solimp + 2i32) as usize]) <= 1.0e-15f32)
    })) {
        (x > 0f32)
    } else {
        false
    }) {
        (x < 1f32)
    } else {
        false
    }) {
        if (power == 1f32) {
            d = (dmax - dmin);
        } else {
            let mut lo = (x <= mid);
            let mut raw = imp_raw_0(x, dmin, dmax, mid, power, lo);
            let mut y = (if lo {
                x
            } else {
                ((width - f32::abs(pos)) / width)
            });
            let mut ym = (if lo { mid } else { (1f32 - mid) });
            if (if (raw >= dmin) { (raw <= dmax) } else { false }) {
                d = (((power * {
                    let temp_1 = (power - 1f32);
                    pow_imp_0(y, temp_1)
                }) / {
                    let temp_2 = (power - 1f32);
                    pow_imp_0(ym, temp_2)
                }) * (dmax - dmin));
            }
        }
    }
    storage_1[dimp as usize] = u32::reinterpret(((if (pos < 0f32) { (-d) } else { d }) / width));
}

#[cube]
fn kbimp_1(
    solref: i32,
    solimp: i32,
    pos_imp: f32,
    h: f32,
    k: i32,
    b: i32,
    imp: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut tc = max(f32::reinterpret(model[solref as usize]), (2f32 * h));
    let mut dr = f32::reinterpret(model[(solref + 1i32) as usize]);
    let mut dmin = min(
        max(
            f32::reinterpret(storage_0[solimp as usize]),
            9.99999974e-5f32,
        ),
        0.999899983f32,
    );
    let mut dmax = min(
        max(
            f32::reinterpret(storage_0[(solimp + 1i32) as usize]),
            9.99999974e-5f32,
        ),
        0.999899983f32,
    );
    let mut width = max(
        1.0e-15f32,
        f32::reinterpret(storage_0[(solimp + 2i32) as usize]),
    );
    let mut mid = min(
        max(
            f32::reinterpret(storage_0[(solimp + 3i32) as usize]),
            9.99999974e-5f32,
        ),
        0.999899983f32,
    );
    let mut power = 2f32;
    storage_1[k as usize] =
        u32::reinterpret((1f32 / max(1.0e-15f32, (((((dmax * dmax) * tc) * tc) * dr) * dr))));
    storage_1[b as usize] = u32::reinterpret((2f32 / max(1.0e-15f32, (dmax * tc))));
    let mut x = (f32::abs(pos_imp) / width);
    if (if (dmin == dmax) {
        true
    } else {
        (f32::reinterpret(storage_0[(solimp + 2i32) as usize]) <= 1.0e-15f32)
    }) {
        storage_1[imp as usize] = u32::reinterpret((0.5f32 * (dmin + dmax)));
    } else {
        if (x <= 0f32) {
            storage_1[imp as usize] = u32::reinterpret(dmin);
        } else {
            if (x >= 1f32) {
                storage_1[imp as usize] = u32::reinterpret(dmax);
            } else {
                if (power == 1f32) {
                    storage_1[imp as usize] = u32::reinterpret(fma(x, (dmax - dmin), dmin));
                } else {
                    storage_1[imp as usize] = u32::reinterpret(min(
                        max(
                            {
                                let temp_1 = (x <= mid);
                                imp_raw_0(x, dmin, dmax, mid, power, temp_1)
                            },
                            dmin,
                        ),
                        dmax,
                    ));
                }
            }
        }
    }
}

#[cube]
fn efc_D_d_0(invw: f32, imp: f32, dimp: f32, D: i32, dD: i32, storage_0: &mut [u32]) {
    let mut R = ((invw * (1f32 - imp)) / imp);
    let mut om = (1f32 - imp);
    storage_0[D as usize] = u32::reinterpret(efc_D_0(invw, imp));
    storage_0[dD as usize] = u32::reinterpret(
        (if (R > 1.0e-15f32) {
            (dimp / ((invw * om) * om))
        } else {
            0f32
        }),
    );
}

#[cube]
fn limit_row_vjp_0(
    sigma: f32,
    pos: f32,
    a: f32,
    v: f32,
    lam: f32,
    k: f32,
    b: f32,
    imp: f32,
    dimp: f32,
    D: f32,
    dD: f32,
    Pphi: i32,
    Pv: i32,
    storage_0: &mut [u32],
) {
    let mut x = (((sigma * a) + ((k * imp) * pos)) + (b * (sigma * v)));
    storage_0[Pphi as usize] =
        u32::reinterpret((lam * ((dD * x) + (D * (k * (imp + (dimp * pos)))))));
    storage_0[Pv as usize] = u32::reinterpret(((D * b) * lam));
}

#[cube]
fn adj_contacts_0(
    s: i32,
    lane: i32,
    dbg_in: i32,
    gpu_adj_ua: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(102usize);
    let private = private_mem.as_mut_slice();
    let mut dbg = NULL.runtime();
    let mut ncon = {
        let temp_1 = ((storage_0[(s + ADJ_HDR) as usize] as i32) & 255i32);
        uniform_int_0(temp_1, 8i32)
    };
    let mut nlim = (((((storage_0[(s + ADJ_HDR) as usize] as i32) as u32) >> (16i32 as u32))
        & (255i32 as u32)) as i32);
    {
        let mut g = lane;
        while (g < 34i32) {
            let mut b = (model[(TABLE_GBODY + g) as usize] as i32);
            {
                let temp_2 = ((s + ADJ_BODY_Q) + (b * 4i32));
                let temp_3 = ((s + ADJ_X) + (b * 3i32));
                let temp_4 = (((s + 1132i32) + ADJ_GX) + (g * 3i32));
                let temp_5 = (((s + 1132i32) + ADJ_GQ) + (g * 4i32));
                geom_pose_0(g, temp_2, temp_3, temp_4, temp_5, model, storage_0)
            };
            g = (g + 32i32);
        }
    }
    if (lane < 3i32) {
        private[0i32 as usize] = u32::reinterpret((if (lane == 0i32) { 1f32 } else { 0f32 }));
        private[1i32 as usize] = u32::reinterpret((if (lane == 1i32) { 1f32 } else { 0f32 }));
        private[2i32 as usize] = u32::reinterpret((if (lane == 2i32) { 1f32 } else { 0f32 }));
        {
            let temp_6 = ((s + ADJ_BODY_Q) + (1i32 * 4i32));
            let temp_7 = (((s + 1132i32) + ADJ_ZR) + (lane * 3i32));
            qrot_8(temp_6, 0i32, temp_7, storage_0, private)
        };
    }
    sync_cube();
    {}
    {}
    let mut below = ((1u32 << (lane as u32)) - 1u32);
    let mut body = (if (lane >= 1i32) {
        (lane < 31i32)
    } else {
        false
    });
    let mut rot = (if (lane == 0i32) {
        true
    } else {
        (lane == 31i32)
    });
    let mut rb = (if body { lane } else { 1i32 });
    let mut rk = (if (lane == 0i32) {
        1i32
    } else {
        (if (lane == 31i32) { 2i32 } else { 0i32 })
    });
    let mut di = (if (rb >= 2i32) {
        (model[(TABLE_DADR + rb) as usize] as i32)
    } else {
        (3i32 + rk)
    });
    let mut ntri = 0i32;
    {
        let mut c0 = 0i32;
        while (c0 < ncon) {
            let mut c = (c0 + lane);
            let mut nb = min(32i32, (ncon - c0));
            let mut on = (c < ncon);
            let mut e = (if on {
                ((storage_0[((s + ADJ_CON) + (c >> 1i32)) as usize]
                    >> ((16i32 * (c & 1i32)) as u32))
                    & 65535u32)
            } else {
                0u32
            });
            let mut pair = ((e & 511u32) as i32);
            let mut slot = ((e >> (9i32 as u32)) as i32);
            let mut dim = (if on {
                (((model[(TABLE_PWORD + pair) as usize] >> (24i32 as u32)) & 15u32) as i32)
            } else {
                0i32
            });
            let mut b3 = ballot((dim == 3i32));
            let mut r0 = ((nlim + c) + (3i32 * (ntri + __popc((b3 & below)))));
            ntri = (ntri + __popc(b3));
            let mut c_use = (if on { true } else { false });
            let mut zone = 0u32;
            if (if c_use { (r0 < 192i32) } else { false }) {
                let mut nr = min((if (dim == 3i32) { 4i32 } else { 1i32 }), (192i32 - r0));
                let mut w = (r0 >> 5i32);
                let mut zz = (storage_0[((s + ADJ_ZONE) + w) as usize] as u64);
                if ((w + 1i32) < ((192i32 + 31i32) / 32i32)) {
                    zz = (zz
                        | ((storage_0[((s + ADJ_ZONE) + (w + 1i32)) as usize] as u64)
                            << (32i32 as u64)));
                }
                zone = (((zz >> ((r0 & 31i32) as u64)) as u32) & ((1u32 << (nr as u32)) - 1u32));
            }
            let mut bad = false;
            let mut cb = (-1i32).runtime();
            {
                let mut k = 0i32;
                while (k < 24i32) {
                    private[(3i32 + k) as usize] = u32::reinterpret(0f32);
                    k = k + 1i32;
                }
            }
            if (if c_use {
                (if (zone != 0u32) { true } else { (dbg != NULL) })
            } else {
                false
            }) {
                bad = (!(adj_contact_one_0(
                    s, c, pair, slot, zone, 3i32, dbg, model, storage_0, private,
                ) < 0f32));
                if (zone != 0u32) {
                    cb = ((model[(TABLE_GBODY
                        + ((model[(TABLE_PWORD + pair) as usize] & 255u32) as i32))
                        as usize] as i32)
                        | ((model[(TABLE_GBODY
                            + (((model[(TABLE_PWORD + pair) as usize] >> (8i32 as u32)) & 255u32)
                                as i32)) as usize] as i32)
                            << 8i32));
                }
            }
            let mut skip = ballot((if on { (!c_use) } else { false }));
            let mut mis = ballot(bad);
            if (lane == 0i32) {
                storage_0[(s + ADJ_FLAGS) as usize] = ((storage_0[(s + ADJ_FLAGS) as usize] as i32)
                    | ((if (skip != 0u32) {
                        (4096u32 as i32)
                    } else {
                        0i32
                    }) | (if (mis != 0u32) {
                        (8192u32 as i32)
                    } else {
                        0i32
                    }))) as u32;
            }
            sync_cube();
            {}
            {}
            private[27i32 as usize] = u32::reinterpret(0f32);
            private[28i32 as usize] = u32::reinterpret(0f32);
            private[29i32 as usize] = u32::reinterpret(0f32);
            private[30i32 as usize] = u32::reinterpret(0f32);
            private[31i32 as usize] = u32::reinterpret(0f32);
            private[32i32 as usize] = u32::reinterpret(0f32);
            private[33i32 as usize] = u32::reinterpret(0f32);
            private[34i32 as usize] = u32::reinterpret(0f32);
            private[35i32 as usize] = u32::reinterpret(0f32);
            let mut pv = 0f32;
            {
                let mut j = 0i32;
                while (j < nb) {
                    let mut skip_temp_8 = false;
                    let mut cj = plane_shuffle(cb, (j as u32));
                    if plane_all((cj < 0i32)) {
                        skip_temp_8 = true;
                    }
                    if !skip_temp_8 {
                        let mut c1 = (cj & 255i32);
                        let mut c2 = (cj >> 8i32);
                        {
                            let mut k = 0i32;
                            while (k < 12i32) {
                                private[(36i32 + k) as usize] = u32::reinterpret(plane_shuffle(
                                    f32::reinterpret(private[(3i32 + k) as usize]),
                                    (j as u32),
                                ));
                                k = k + 1i32;
                            }
                        }
                        let mut i2 = ((model[(TABLE_ANCMASK + c2) as usize] >> (rb as u32)) & 1u32);
                        let mut i1 = ((model[(TABLE_ANCMASK + c1) as usize] >> (rb as u32)) & 1u32);
                        if (if (if body { true } else { rot }) {
                            (i1 != i2)
                        } else {
                            false
                        }) {
                            let mut sg = (if (i2 != 0u32) { 1f32 } else { (-1f32) });
                            let mut vi =
                                (sg * f32::reinterpret(storage_0[((s + ADJ_V) + di) as usize]));
                            let mut ai =
                                (sg * f32::reinterpret(storage_0[((s + ADJ_A) + di) as usize]));
                            let mut li =
                                (sg * f32::reinterpret(storage_0[((s + ADJ_LAM) + di) as usize]));
                            let mut z = (if (rb >= 2i32) {
                                ((s + ADJ_Z) + (rb * 3i32))
                            } else {
                                (((s + 1132i32) + ADJ_ZR) + (rk * 3i32))
                            });
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(66i32 + k) as usize] = u32::reinterpret(
                                        f32::reinterpret(private[(36i32 + k) as usize]),
                                    );
                                    private[(60i32 + k) as usize] = u32::reinterpret(
                                        (((vi * f32::reinterpret(private[(66i32 + k) as usize]))
                                            + (ai
                                                * f32::reinterpret(
                                                    private[(36i32 + (3i32 + k)) as usize],
                                                )))
                                            + (li
                                                * f32::reinterpret(
                                                    private[(36i32 + (6i32 + k)) as usize],
                                                ))),
                                    );
                                    private[(63i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[(36i32 + (9i32 + k)) as usize])
                                            - f32::reinterpret(
                                                storage_0
                                                    [(((s + ADJ_X) + (rb * 3i32)) + k) as usize],
                                            )),
                                    );
                                    k = k + 1i32;
                                }
                            }
                            cross_0(z, 63i32, 69i32, storage_0, private);
                            pv = (pv + (sg * dot3_0(69i32, 66i32, private)));
                            cross_0(z, 60i32, 72i32, storage_0, private);
                            cross_3(63i32, 60i32, 75i32, private);
                            cross_0(z, 75i32, 78i32, storage_0, private);
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(27i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[(27i32 + k) as usize])
                                            + f32::reinterpret(private[(72i32 + k) as usize])),
                                    );
                                    private[(30i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[(30i32 + k) as usize])
                                            + f32::reinterpret(private[(78i32 + k) as usize])),
                                    );
                                    k = k + 1i32;
                                }
                            }
                            if (lane == 1i32) {
                                {
                                    let mut k = 0i32;
                                    while (k < 3i32) {
                                        private[(33i32 + k) as usize] = u32::reinterpret(
                                            (f32::reinterpret(private[(33i32 + k) as usize])
                                                + (sg
                                                    * f32::reinterpret(
                                                        private[(66i32 + k) as usize],
                                                    ))),
                                        );
                                        k = k + 1i32;
                                    }
                                }
                            }
                        }
                        if plane_all((c1 != 0i32)) {
                            {
                                let mut k = 12i32;
                                while (k < 18i32) {
                                    private[(36i32 + k) as usize] =
                                        u32::reinterpret(plane_shuffle(
                                            f32::reinterpret(private[(3i32 + k) as usize]),
                                            (j as u32),
                                        ));
                                    k = k + 1i32;
                                }
                            }
                            if (if body { (rb == c1) } else { false }) {
                                {
                                    let mut k = 0i32;
                                    while (k < 3i32) {
                                        private[(27i32 + k) as usize] = u32::reinterpret(
                                            (f32::reinterpret(private[(27i32 + k) as usize])
                                                + f32::reinterpret(
                                                    private[(36i32 + (12i32 + k)) as usize],
                                                )),
                                        );
                                        private[(30i32 + k) as usize] = u32::reinterpret(
                                            (f32::reinterpret(private[(30i32 + k) as usize])
                                                + f32::reinterpret(
                                                    private[(36i32 + (15i32 + k)) as usize],
                                                )),
                                        );
                                        k = k + 1i32;
                                    }
                                }
                            }
                        }
                        {
                            let mut k = 18i32;
                            while (k < 24i32) {
                                private[(36i32 + k) as usize] = u32::reinterpret(plane_shuffle(
                                    f32::reinterpret(private[(3i32 + k) as usize]),
                                    (j as u32),
                                ));
                                k = k + 1i32;
                            }
                        }
                        if (if body { (rb == c2) } else { false }) {
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(27i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[(27i32 + k) as usize])
                                            + f32::reinterpret(
                                                private[(36i32 + (18i32 + k)) as usize],
                                            )),
                                    );
                                    private[(30i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[(30i32 + k) as usize])
                                            + f32::reinterpret(
                                                private[(36i32 + (21i32 + k)) as usize],
                                            )),
                                    );
                                    k = k + 1i32;
                                }
                            }
                        }
                    }
                    j = j + 1i32;
                }
            }
            private[81i32 as usize] = u32::reinterpret(f32::reinterpret(private[27i32 as usize]));
            private[82i32 as usize] = u32::reinterpret(f32::reinterpret(private[28i32 as usize]));
            private[83i32 as usize] = u32::reinterpret(f32::reinterpret(private[29i32 as usize]));
            private[84i32 as usize] = u32::reinterpret(f32::reinterpret(private[30i32 as usize]));
            private[85i32 as usize] = u32::reinterpret(f32::reinterpret(private[31i32 as usize]));
            private[86i32 as usize] = u32::reinterpret(f32::reinterpret(private[32i32 as usize]));
            private[87i32 as usize] = u32::reinterpret(pv);
            {
                let mut k = 0i32;
                while (k < 7i32) {
                    private[(88i32 + k) as usize] = u32::reinterpret(plane_shuffle(
                        f32::reinterpret(private[(81i32 + k) as usize]),
                        (0i32 as u32),
                    ));
                    private[(95i32 + k) as usize] = u32::reinterpret(plane_shuffle(
                        f32::reinterpret(private[(81i32 + k) as usize]),
                        (31i32 as u32),
                    ));
                    k = k + 1i32;
                }
            }
            if body {
                if (lane == 1i32) {
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(27i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(27i32 + k) as usize])
                                    + (f32::reinterpret(private[(88i32 + k) as usize])
                                        + f32::reinterpret(private[(95i32 + k) as usize]))),
                            );
                            private[(30i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(30i32 + k) as usize])
                                    + (f32::reinterpret(private[(88i32 + (3i32 + k)) as usize])
                                        + f32::reinterpret(
                                            private[(95i32 + (3i32 + k)) as usize],
                                        ))),
                            );
                            storage_0[(((s + 1132i32) + ADJ_PV) + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(
                                    storage_0[(((s + 1132i32) + ADJ_PV) + k) as usize],
                                ) + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    storage_0[(((s + 1132i32) + ADJ_PV) + 4i32) as usize] = u32::reinterpret(
                        (f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PV) + 4i32) as usize])
                            + f32::reinterpret(private[94i32 as usize])),
                    );
                    storage_0[(((s + 1132i32) + ADJ_PV) + 5i32) as usize] = u32::reinterpret(
                        (f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PV) + 5i32) as usize])
                            + f32::reinterpret(private[101i32 as usize])),
                    );
                }
                {
                    let mut k = 0i32;
                    while (k < 3i32) {
                        gpu_adj_ua[(((storage_0[(s + ADJ_FB) as usize] as i32) + (rb * 3i32)) + k)
                            as usize] = u32::reinterpret(
                            (f32::reinterpret(
                                gpu_adj_ua[(((storage_0[(s + ADJ_FB) as usize] as i32)
                                    + (rb * 3i32))
                                    + k) as usize],
                            ) + f32::reinterpret(private[(27i32 + k) as usize])),
                        );
                        gpu_adj_ua[(((storage_0[(s + ADJ_TB) as usize] as i32) + (rb * 3i32)) + k)
                            as usize] = u32::reinterpret(
                            (f32::reinterpret(
                                gpu_adj_ua[(((storage_0[(s + ADJ_TB) as usize] as i32)
                                    + (rb * 3i32))
                                    + k) as usize],
                            ) + f32::reinterpret(private[(30i32 + k) as usize])),
                        );
                        k = k + 1i32;
                    }
                }
                storage_0[(((s + 1132i32) + ADJ_PV) + di) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PV) + di) as usize]) + pv),
                );
            }
            sync_cube();
            {}
            c0 = (c0 + 32i32);
        }
    }
}

#[cube]
fn qrot_8(q: i32, v: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut tx = (2f32
        * ((f32::reinterpret(storage_0[(q + 2i32) as usize])
            * f32::reinterpret(storage_1[(v + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_1[(v + 1i32) as usize]))));
    let mut ty = (2f32
        * ((f32::reinterpret(storage_0[(q + 3i32) as usize])
            * f32::reinterpret(storage_1[v as usize]))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_1[(v + 2i32) as usize]))));
    let mut tz = (2f32
        * ((f32::reinterpret(storage_0[(q + 1i32) as usize])
            * f32::reinterpret(storage_1[(v + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_1[v as usize]))));
    storage_0[o as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[v as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tx))
            + (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tz))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize]) * ty)),
    );
    storage_0[(o + 1i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[(v + 1i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * ty))
            + (f32::reinterpret(storage_0[(q + 3i32) as usize]) * tx))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize]) * tz)),
    );
    storage_0[(o + 2i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[(v + 2i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tz))
            + (f32::reinterpret(storage_0[(q + 1i32) as usize]) * ty))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tx)),
    );
}

#[cube]
fn adj_contact_one_0(
    s: i32,
    c: i32,
    pair: i32,
    slot: i32,
    zone: u32,
    cs: i32,
    dbg: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) -> f32 {
    let mut private_mem = Array::<u32>::new(104usize);
    let private = private_mem.as_mut_slice();
    let mut g1 = ((model[(TABLE_PWORD + pair) as usize] & 255u32) as i32);
    let mut g2 = (((model[(TABLE_PWORD + pair) as usize] >> (8i32 as u32)) & 255u32) as i32);
    let mut b1 = (model[(TABLE_GBODY + g1) as usize] as i32);
    let mut b2 = (model[(TABLE_GBODY + g2) as usize] as i32);
    let mut dim = (((model[(TABLE_PWORD + pair) as usize] >> (24i32 as u32)) & 15u32) as i32);
    let mut br = {
        let temp_1 = ((s + 1132i32) + ADJ_GX);
        let temp_2 = ((s + 1132i32) + ADJ_GQ);
        adj_pair_geom_0(
            pair, slot, temp_1, temp_2, 0i32, 1i32, 4i32, 13i32, NULL, NULL, model, storage_0,
            private,
        )
    };
    let mut mu =
        (if ((((model[(TABLE_PWORD + pair) as usize] >> (28i32 as u32)) & 1u32) as i32) != 0i32) {
            f32::reinterpret(storage_0[(s + ADJ_FRIC) as usize])
        } else {
            f32::reinterpret(
                model[(TABLE_PSET
                    + (8i32
                        * (((model[(TABLE_PWORD + pair) as usize] >> (16i32 as u32)) & 255u32)
                            as i32))) as usize],
            )
        });
    {
        let temp_3 = ((TABLE_PSET
            + (8i32
                * (((model[(TABLE_PWORD + pair) as usize] >> (16i32 as u32)) & 255u32) as i32)))
            + 1i32);
        let temp_4 = ((TABLE_PSET
            + (8i32
                * (((model[(TABLE_PWORD + pair) as usize] >> (16i32 as u32)) & 255u32) as i32)))
            + 3i32);
        let temp_5 = f32::reinterpret(private[0i32 as usize]);
        let temp_6 = contact_invw_0(pair, mu, model);
        adj_row_impedance_0(temp_3, temp_4, temp_5, temp_6, 14i32, model, private)
    };
    let mut k = f32::reinterpret(private[14i32 as usize]);
    let mut b = f32::reinterpret(private[15i32 as usize]);
    let mut imp = f32::reinterpret(private[16i32 as usize]);
    let mut dimp = f32::reinterpret(private[17i32 as usize]);
    let mut D = f32::reinterpret(private[18i32 as usize]);
    let mut dD = f32::reinterpret(private[19i32 as usize]);
    private[20i32 as usize] = u32::reinterpret(0f32);
    private[21i32 as usize] = u32::reinterpret(0f32);
    private[22i32 as usize] = u32::reinterpret(0f32);
    private[23i32 as usize] = u32::reinterpret(0f32);
    private[24i32 as usize] = u32::reinterpret(0f32);
    private[25i32 as usize] = u32::reinterpret(0f32);
    private[26i32 as usize] = u32::reinterpret(0f32);
    private[27i32 as usize] = u32::reinterpret(0f32);
    private[28i32 as usize] = u32::reinterpret(0f32);
    private[29i32 as usize] = u32::reinterpret(0f32);
    private[30i32 as usize] = u32::reinterpret(0f32);
    private[31i32 as usize] = u32::reinterpret(0f32);
    private[32i32 as usize] = u32::reinterpret(0f32);
    private[33i32 as usize] = u32::reinterpret(0f32);
    private[34i32 as usize] = u32::reinterpret(0f32);
    private[35i32 as usize] = u32::reinterpret(0f32);
    private[36i32 as usize] = u32::reinterpret(0f32);
    private[37i32 as usize] = u32::reinterpret(0f32);
    let mut m1 = model[(TABLE_ANCMASK + b1) as usize];
    let mut m2 = model[(TABLE_ANCMASK + b2) as usize];
    let mut sup = (m1 ^ m2);
    if (((sup >> (1i32 as u32)) & 1u32) != 0u32) {
        let mut sg = (if (((m2 >> (1i32 as u32)) & 1u32) != 0u32) {
            1f32
        } else {
            (-1f32)
        });
        {
            let mut t = 0i32;
            while (t < 3i32) {
                private[(20i32 + t) as usize] = u32::reinterpret(
                    (sg * f32::reinterpret(storage_0[((s + ADJ_V) + t) as usize])),
                );
                private[(23i32 + t) as usize] = u32::reinterpret(
                    (sg * f32::reinterpret(storage_0[((s + ADJ_A) + t) as usize])),
                );
                private[(26i32 + t) as usize] = u32::reinterpret(
                    (sg * f32::reinterpret(storage_0[((s + ADJ_LAM) + t) as usize])),
                );
                t = t + 1i32;
            }
        }
    }
    let mut hb = (sup & (!3u32));
    let mut i = (if (((sup >> (1i32 as u32)) & 1u32) != 0u32) {
        3i32
    } else {
        (if (hb != 0u32) {
            ((__ffs((hb as i32)) - 1i32) + 4i32)
        } else {
            35i32
        })
    });
    {
        while (i < 35i32) {
            let mut bi = (if (i < 6i32) { 1i32 } else { (i - 4i32) });
            if (i >= 6i32) {
                hb = (hb & (hb - 1u32));
            }
            let mut sg = (if (((m2 >> (bi as u32)) & 1u32) != 0u32) {
                1f32
            } else {
                (-1f32)
            });
            let mut vi = (sg * f32::reinterpret(storage_0[((s + ADJ_V) + i) as usize]));
            let mut ai = (sg * f32::reinterpret(storage_0[((s + ADJ_A) + i) as usize]));
            let mut li = (sg * f32::reinterpret(storage_0[((s + ADJ_LAM) + i) as usize]));
            let mut z = (if (i < 6i32) {
                (((s + 1132i32) + ADJ_ZR) + ((i - 3i32) * 3i32))
            } else {
                ((s + ADJ_Z) + (bi * 3i32))
            });
            {
                let mut t = 0i32;
                while (t < 3i32) {
                    private[(38i32 + t) as usize] = u32::reinterpret(
                        (f32::reinterpret(private[(1i32 + t) as usize])
                            - f32::reinterpret(
                                storage_0[(((s + ADJ_X) + (bi * 3i32)) + t) as usize],
                            )),
                    );
                    t = t + 1i32;
                }
            }
            cross_0(z, 38i32, 41i32, storage_0, private);
            {
                let mut t = 0i32;
                while (t < 3i32) {
                    private[(20i32 + t) as usize] = u32::reinterpret(
                        (f32::reinterpret(private[(20i32 + t) as usize])
                            + (vi * f32::reinterpret(private[(41i32 + t) as usize]))),
                    );
                    private[(23i32 + t) as usize] = u32::reinterpret(
                        (f32::reinterpret(private[(23i32 + t) as usize])
                            + (ai * f32::reinterpret(private[(41i32 + t) as usize]))),
                    );
                    private[(26i32 + t) as usize] = u32::reinterpret(
                        (f32::reinterpret(private[(26i32 + t) as usize])
                            + (li * f32::reinterpret(private[(41i32 + t) as usize]))),
                    );
                    private[(29i32 + t) as usize] = u32::reinterpret(
                        (f32::reinterpret(private[(29i32 + t) as usize])
                            + (vi * f32::reinterpret(storage_0[(z + t) as usize]))),
                    );
                    private[(32i32 + t) as usize] = u32::reinterpret(
                        (f32::reinterpret(private[(32i32 + t) as usize])
                            + (ai * f32::reinterpret(storage_0[(z + t) as usize]))),
                    );
                    private[(35i32 + t) as usize] = u32::reinterpret(
                        (f32::reinterpret(private[(35i32 + t) as usize])
                            + (li * f32::reinterpret(storage_0[(z + t) as usize]))),
                    );
                    t = t + 1i32;
                }
            }
            i = (if (i < 5i32) {
                (i + 1i32)
            } else {
                (if (hb != 0u32) {
                    ((__ffs((hb as i32)) - 1i32) + 4i32)
                } else {
                    35i32
                })
            });
        }
    }
    {
        let temp_7 = f32::reinterpret(private[0i32 as usize]);
        contact_psi_vjp_0(
            20i32, 23i32, 26i32, 4i32, mu, dim, zone, temp_7, D, dD, k, b, imp, dimp, 44i32, 47i32,
            50i32, 53i32, 57i32, private,
        )
    };
    private[54i32 as usize] = u32::reinterpret({
        let temp_9 = {
            let temp_8 = 0f32;
            private[56i32 as usize] = u32::reinterpret(temp_8);
            temp_8
        };
        private[55i32 as usize] = u32::reinterpret(temp_9);
        temp_9
    });
    contact_pbar_motion_0(44i32, 47i32, 50i32, 29i32, 32i32, 35i32, 54i32, private);
    {
        let mut t = 0i32;
        while (t < 12i32) {
            private[(66i32 + t) as usize] = u32::reinterpret(0f32);
            t = t + 1i32;
        }
    }
    if (zone != 0u32) {
        {
            let temp_10 = ((s + 1132i32) + ADJ_GX);
            let temp_11 = ((s + 1132i32) + ADJ_GQ);
            adj_pair_geom_1(
                pair, slot, temp_10, temp_11, 78i32, 79i32, 82i32, 91i32, 53i32, 92i32, model,
                storage_0, private,
            )
        };
        if (b1 != 0i32) {
            {
                let temp_12 = (((s + 1132i32) + ADJ_GX) + (g1 * 3i32));
                let temp_13 = ((s + ADJ_X) + (b1 * 3i32));
                geom_to_body_vjp_0(
                    temp_12, temp_13, 92i32, 95i32, 66i32, 69i32, storage_0, private,
                )
            };
        }
        {
            let temp_14 = (((s + 1132i32) + ADJ_GX) + (g2 * 3i32));
            let temp_15 = ((s + ADJ_X) + (b2 * 3i32));
            geom_to_body_vjp_0(
                temp_14, temp_15, 98i32, 101i32, 72i32, 75i32, storage_0, private,
            )
        };
    }
    {
        let mut t = 0i32;
        while (t < 3i32) {
            storage_1[(cs + t) as usize] =
                u32::reinterpret(f32::reinterpret(private[(44i32 + t) as usize]));
            storage_1[(cs + (3i32 + t)) as usize] =
                u32::reinterpret(f32::reinterpret(private[(47i32 + t) as usize]));
            storage_1[(cs + (6i32 + t)) as usize] =
                u32::reinterpret(f32::reinterpret(private[(50i32 + t) as usize]));
            storage_1[(cs + (9i32 + t)) as usize] =
                u32::reinterpret(f32::reinterpret(private[(1i32 + t) as usize]));
            t = t + 1i32;
        }
    }
    {
        let mut t = 0i32;
        while (t < 12i32) {
            storage_1[(cs + (12i32 + t)) as usize] =
                u32::reinterpret(f32::reinterpret(private[(66i32 + t) as usize]));
            t = t + 1i32;
        }
    }
    f32::reinterpret(private[0i32 as usize])
}

#[cube]
fn adj_pair_geom_0(
    pair: i32,
    slot: i32,
    gx: i32,
    gq: i32,
    dist: i32,
    pos: i32,
    fr: i32,
    nu: i32,
    cot: i32,
    gb: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) -> i32 {
    let mut g1 = ((model[(TABLE_PWORD + pair) as usize] & 255u32) as i32);
    let mut g2 = (((model[(TABLE_PWORD + pair) as usize] >> (8i32 as u32)) & 255u32) as i32);
    {
        let temp_1 = (model[(TABLE_GTYPE + g1) as usize] as i32);
        let temp_2 = (model[(TABLE_GTYPE + g2) as usize] as i32);
        let temp_3 = (gx + (g1 * 3i32));
        let temp_4 = (gq + (g1 * 4i32));
        let temp_5 = (TABLE_GSIZE + (3i32 * g1));
        let temp_6 = (gx + (g2 * 3i32));
        let temp_7 = (gq + (g2 * 4i32));
        let temp_8 = (TABLE_GSIZE + (3i32 * g2));
        adj_contact_geom_0(
            temp_1, temp_2, slot, temp_3, temp_4, temp_5, temp_6, temp_7, temp_8, dist, pos, fr,
            nu, cot, gb, model, storage_0, storage_1,
        )
    }
}

#[cube]
fn adj_contact_geom_0(
    t1: i32,
    t2: i32,
    slot: i32,
    p1: i32,
    q1: i32,
    sz1: i32,
    p2: i32,
    q2: i32,
    sz2: i32,
    dist: i32,
    pos: i32,
    fr: i32,
    nu: i32,
    cot: i32,
    gb: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) -> i32 {
    let mut private_mem = Array::<u32>::new(94usize);
    let private = private_mem.as_mut_slice();
    let mut c_returned = false;
    let mut c_result = 0i32;
    let mut br = 0i32;
    storage_1[nu as usize] = u32::reinterpret(f32::reinterpret(2139095040i32));
    if (cot != NULL) {
        {
            let mut k = 0i32;
            while (k < 12i32) {
                k = k + 1i32;
            }
        }
    }
    if (t1 == 0i32) {
        zaxis_rn_0(q1, 0i32, storage_0, private);
        if (t2 == 1i32) {
            storage_1[dist as usize] = u32::reinterpret({
                let temp_1 = f32::reinterpret(model[sz2 as usize]);
                plane_point_1(p1, 0i32, p2, temp_1, pos, storage_0, private, storage_1)
            });
            make_frame_1(0i32, fr, private, storage_1);
            if (!(if ((-0.5f32) < f32::reinterpret(private[1i32 as usize])) {
                (f32::reinterpret(private[1i32 as usize]) < 0.5f32)
            } else {
                false
            })) {
                br = (br | 16i32);
            }
            if (cot != NULL) {
                let mut pn = {
                    let temp_2 = (cot + 1i32);
                    dot3_2(0i32, temp_2, private)
                };
                {
                    let mut k = 0i32;
                    while (k < 3i32) {
                        k = k + 1i32;
                    }
                }
            }
            c_result = br;
            c_returned = true;
        }
        if !c_returned {
            if (t2 != 2i32) {
                c_result = (-1i32);
                c_returned = true;
            }
            if !c_returned {
                zaxis_rn_0(q2, 3i32, storage_0, private);
                let mut bn = plane_capsule_frame_1(0i32, 3i32, fr, private, storage_1);
                let mut b = (fr + 3i32);
                if (bn < 0.5f32) {
                    br = (br | 8i32);
                    if (!(if ((-0.5f32) < f32::reinterpret(private[1i32 as usize])) {
                        (f32::reinterpret(private[1i32 as usize]) < 0.5f32)
                    } else {
                        false
                    })) {
                        br = (br | 16i32);
                    }
                }
                let mut sg = (if (slot == 0i32) { 1f32 } else { (-1f32) });
                {
                    let temp_3 = f32::reinterpret(model[(sz2 + 1i32) as usize]);
                    capsule_end_1(p2, 3i32, temp_3, slot, 6i32, storage_0, private)
                };
                storage_1[dist as usize] = u32::reinterpret({
                    let temp_4 = f32::reinterpret(model[sz2 as usize]);
                    plane_point_2(p1, 0i32, 6i32, temp_4, pos, storage_0, private, storage_1)
                });
                if (cot != NULL) {
                    let mut pn = {
                        let temp_5 = (cot + 1i32);
                        dot3_2(0i32, temp_5, private)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(9i32 + k) as usize] = u32::reinterpret(
                                ((sg * f32::reinterpret(model[(sz2 + 1i32) as usize])) * 0f32),
                            );
                            k = k + 1i32;
                        }
                    }
                    if (!((br & 8i32) != 0i32)) {
                        {
                            let temp_6 = (cot + 10i32);
                            cross_5(temp_6, 0i32, 12i32, private)
                        };
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(12i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(12i32 + k) as usize]) + 0f32),
                                );
                                k = k + 1i32;
                            }
                        }
                        let mut bu = dot3_1(b, 12i32, storage_1, private);
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(12i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(12i32 + k) as usize])
                                        - (f32::reinterpret(storage_1[(b + k) as usize]) * bu)),
                                );
                                k = k + 1i32;
                            }
                        }
                        let mut un = dot3_0(0i32, 12i32, private);
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(9i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(9i32 + k) as usize])
                                        + ((f32::reinterpret(private[(12i32 + k) as usize])
                                            - (f32::reinterpret(private[k as usize]) * un))
                                            / bn)),
                                );
                                k = k + 1i32;
                            }
                        }
                    }
                    {
                        let temp_7 = (gb + 9i32);
                        cross_6(3i32, 9i32, temp_7, private)
                    };
                }
                c_result = br;
                c_returned = true;
            }
        }
    }
    if !c_returned {
        private[18i32 as usize] = u32::reinterpret(0f32);
        private[19i32 as usize] = u32::reinterpret(0f32);
        private[20i32 as usize] = u32::reinterpret(0f32);
        private[21i32 as usize] = u32::reinterpret(0f32);
        private[22i32 as usize] = u32::reinterpret(0f32);
        private[23i32 as usize] = u32::reinterpret(0f32);
        if (if (t1 == 1i32) { (t2 == 1i32) } else { false }) {
            storage_1[nu as usize] = u32::reinterpret({
                let temp_8 = f32::reinterpret(model[sz1 as usize]);
                let temp_9 = f32::reinterpret(model[sz2 as usize]);
                sphere_sphere_2(
                    p1, temp_8, p2, temp_9, dist, pos, 15i32, storage_0, storage_1, private,
                )
            });
            make_frame_1(15i32, fr, private, storage_1);
            if (!(if ((-0.5f32) < f32::reinterpret(private[16i32 as usize])) {
                (f32::reinterpret(private[16i32 as usize]) < 0.5f32)
            } else {
                false
            })) {
                br = (br | 16i32);
            }
            if (cot != NULL) {
                {
                    let temp_10 = (cot + 4i32);
                    make_frame_vjp_0(fr, temp_10, 24i32, storage_1, private)
                };
                {
                    let temp_11 = f32::reinterpret(storage_1[nu as usize]);
                    let temp_12 = f32::reinterpret(storage_1[dist as usize]);
                    let temp_13 = f32::reinterpret(model[sz1 as usize]);
                    let temp_14 = (cot + 1i32);
                    let temp_15 = (gb + 6i32);
                    sphere_core_vjp_0(
                        15i32, temp_11, temp_12, temp_13, 0f32, temp_14, 24i32, gb, temp_15,
                        private,
                    )
                };
            }
            c_result = br;
            c_returned = true;
        }
        if !c_returned {
            if (if (t1 == 1i32) { (t2 == 2i32) } else { false }) {
                zaxis_rn_0(q2, 27i32, storage_0, private);
                let mut raw = {
                    let temp_16 = f32::reinterpret(model[(sz2 + 1i32) as usize]);
                    segment_point_1(
                        p1, p2, 27i32, temp_16, 30i32, 33i32, 36i32, 42i32, 43i32, 39i32,
                        storage_0, private,
                    )
                };
                storage_1[nu as usize] = u32::reinterpret({
                    let temp_17 = f32::reinterpret(model[sz1 as usize]);
                    let temp_18 = f32::reinterpret(model[sz2 as usize]);
                    sphere_sphere_3(
                        p1, temp_17, 39i32, temp_18, dist, pos, 15i32, storage_0, private,
                        storage_1,
                    )
                });
                make_frame_1(15i32, fr, private, storage_1);
                if (!(if ((-0.5f32) < f32::reinterpret(private[16i32 as usize])) {
                    (f32::reinterpret(private[16i32 as usize]) < 0.5f32)
                } else {
                    false
                })) {
                    br = (br | 16i32);
                }
                let mut free_t = (if (raw >= 0f32) { (raw < 1f32) } else { false });
                if free_t {
                    br = (br | 2i32);
                }
                if (cot != NULL) {
                    {
                        let temp_19 = (cot + 4i32);
                        make_frame_vjp_0(fr, temp_19, 24i32, storage_1, private)
                    };
                    {
                        let temp_20 = f32::reinterpret(storage_1[nu as usize]);
                        let temp_21 = f32::reinterpret(storage_1[dist as usize]);
                        let temp_22 = f32::reinterpret(model[sz1 as usize]);
                        let temp_23 = (cot + 1i32);
                        sphere_core_vjp_1(
                            15i32, temp_20, temp_21, temp_22, 0f32, temp_23, 24i32, gb, 21i32,
                            private,
                        )
                    };
                    let mut tb = dot3_0(33i32, 21i32, private);
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(44i32 + k) as usize] =
                                u32::reinterpret(f32::reinterpret(private[(21i32 + k) as usize]));
                            private[(47i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[43i32 as usize])
                                    * f32::reinterpret(private[(21i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    if free_t {
                        let mut al = (tb / f32::reinterpret(private[42i32 as usize]));
                        let mut gm = (((-f32::reinterpret(private[43i32 as usize])) * tb)
                            / f32::reinterpret(private[42i32 as usize]));
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(44i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(44i32 + k) as usize])
                                        - (al * f32::reinterpret(private[(33i32 + k) as usize]))),
                                );
                                private[(47i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(47i32 + k) as usize])
                                        + ((al * f32::reinterpret(private[(36i32 + k) as usize]))
                                            + ((2f32 * gm)
                                                * f32::reinterpret(
                                                    private[(33i32 + k) as usize],
                                                )))),
                                );
                                k = k + 1i32;
                            }
                        }
                    }
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(50i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(model[(sz2 + 1i32) as usize])
                                    * ((2f32 * f32::reinterpret(private[(47i32 + k) as usize]))
                                        - f32::reinterpret(private[(44i32 + k) as usize]))),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_24 = (gb + 9i32);
                        cross_6(27i32, 50i32, temp_24, private)
                    };
                }
                c_result = br;
                c_returned = true;
            }
            if !c_returned {
                if (if (t1 != 2i32) { true } else { (t2 != 2i32) }) {
                    c_result = (-1i32);
                    c_returned = true;
                }
                if !c_returned {
                    {
                        let temp_25 = f32::reinterpret(model[(sz1 + 1i32) as usize]);
                        let temp_26 = f32::reinterpret(model[(sz2 + 1i32) as usize]);
                        capcap_setup_1(p1, q1, temp_25, p2, q2, temp_26, 53i32, storage_0, private)
                    };
                    let mut a1 = (53i32 + CAP_CAP_A1);
                    let mut a2 = (53i32 + CAP_CAP_A2);
                    let mut dif = (53i32 + CAP_CAP_DIF);
                    let mut ma = f32::reinterpret(private[(53i32 + CAP_CAP_MA) as usize]);
                    let mut mb = f32::reinterpret(private[(53i32 + CAP_CAP_MB) as usize]);
                    let mut mc = f32::reinterpret(private[(53i32 + CAP_CAP_MC) as usize]);
                    let mut det = f32::reinterpret(private[(53i32 + CAP_CAP_DET) as usize]);
                    if (f32::abs(det) >= 1.0e-15f32) {
                        capcap_params_0(53i32, 68i32, 69i32, 71i32, 72i32, 70i32, private);
                    } else {
                        br = (br | 4i32);
                        capcap_candidate_0(53i32, slot, 68i32, 69i32, 71i32, 72i32, 70i32, private);
                    }
                    if (private[71i32 as usize] != 0u32) {
                        br = (br | 1i32);
                    }
                    if (private[72i32 as usize] != 0u32) {
                        br = (br | 2i32);
                    }
                    storage_1[nu as usize] = u32::reinterpret({
                        let temp_27 = f32::reinterpret(private[68i32 as usize]);
                        let temp_28 = f32::reinterpret(private[69i32 as usize]);
                        let temp_29 = f32::reinterpret(model[sz1 as usize]);
                        let temp_30 = f32::reinterpret(model[sz2 as usize]);
                        capcap_core_1(
                            p1, p2, 53i32, temp_27, temp_28, temp_29, temp_30, dist, pos, 15i32,
                            storage_0, private, storage_1,
                        )
                    });
                    make_frame_1(15i32, fr, private, storage_1);
                    if (!(if ((-0.5f32) < f32::reinterpret(private[16i32 as usize])) {
                        (f32::reinterpret(private[16i32 as usize]) < 0.5f32)
                    } else {
                        false
                    })) {
                        br = (br | 16i32);
                    }
                    if (cot != NULL) {
                        {
                            let temp_31 = (cot + 4i32);
                            make_frame_vjp_0(fr, temp_31, 24i32, storage_1, private)
                        };
                        let mut xb1 = 0f32;
                        let mut xb2 = 0f32;
                        cross_3(a1, a2, 79i32, private);
                        let mut ww = dot3_0(79i32, 79i32, private);
                        let mut wok = (ww > ((9.99999996e-13f32 * ma) * mc));
                        if (if (if (private[71i32 as usize] != 0u32) {
                            (private[72i32 as usize] != 0u32)
                        } else {
                            false
                        }) {
                            (ww < ((0.00120000006f32 * ma) * mc))
                        } else {
                            false
                        }) {
                            private[71i32 as usize] = ({
                                let temp_32 = false;
                                private[72i32 as usize] = (temp_32) as u32;
                                temp_32
                            }) as u32;
                        }
                        if (if (if (if (private[71i32 as usize] != 0u32) {
                            (private[72i32 as usize] != 0u32)
                        } else {
                            false
                        }) {
                            (f32::reinterpret(storage_1[nu as usize]) > 0f32)
                        } else {
                            false
                        }) {
                            wok
                        } else {
                            false
                        }) {
                            let mut pb = (cot + 1i32);
                            let mut hp = (f32::reinterpret(model[sz1 as usize])
                                + (0.5f32 * f32::reinterpret(storage_1[dist as usize])));
                            let mut dt = (0f32 + (0.5f32 * dot3_2(15i32, pb, private)));
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(82i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[(24i32 + k) as usize])
                                            + (hp * 0f32)),
                                    );
                                    k = k + 1i32;
                                }
                            }
                            let mut nt = dot3_0(15i32, 82i32, private);
                            let mut f = ({
                                let temp_33 = f32::reinterpret(storage_1[nu as usize]);
                                adj_kappa_nu_0(temp_33)
                            } * (1.0f32 / ww.sqrt()));
                            if (dot3_0(15i32, 79i32, private) < 0f32) {
                                f = (-f);
                            }
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(82i32 + k) as usize] = u32::reinterpret(
                                        (f * (f32::reinterpret(private[(82i32 + k) as usize])
                                            - (f32::reinterpret(private[(15i32 + k) as usize])
                                                * nt))),
                                    );
                                    k = k + 1i32;
                                }
                            }
                            cross_3(a2, 82i32, 85i32, private);
                            cross_3(82i32, a1, 88i32, private);
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(21i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[(15i32 + k) as usize]) * dt),
                                    );
                                    private[(18i32 + k) as usize] = u32::reinterpret(
                                        (0f32 - f32::reinterpret(private[(21i32 + k) as usize])),
                                    );
                                    private[(73i32 + k) as usize] = u32::reinterpret(
                                        ((f32::reinterpret(private[68i32 as usize])
                                            * f32::reinterpret(private[(18i32 + k) as usize]))
                                            + f32::reinterpret(private[(85i32 + k) as usize])),
                                    );
                                    private[(76i32 + k) as usize] = u32::reinterpret(
                                        ((f32::reinterpret(private[69i32 as usize])
                                            * f32::reinterpret(private[(21i32 + k) as usize]))
                                            + f32::reinterpret(private[(88i32 + k) as usize])),
                                    );
                                    k = k + 1i32;
                                }
                            }
                            xb1 = dot3_2(a1, pb, private);
                            xb2 = 0f32;
                        } else {
                            {
                                let temp_34 = f32::reinterpret(storage_1[nu as usize]);
                                let temp_35 = f32::reinterpret(storage_1[dist as usize]);
                                let temp_36 = f32::reinterpret(model[sz1 as usize]);
                                let temp_37 = (cot + 1i32);
                                sphere_core_vjp_2(
                                    15i32, temp_34, temp_35, temp_36, 0f32, temp_37, 24i32, 18i32,
                                    21i32, private,
                                )
                            };
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(73i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[68i32 as usize])
                                            * f32::reinterpret(private[(18i32 + k) as usize])),
                                    );
                                    private[(76i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[69i32 as usize])
                                            * f32::reinterpret(private[(21i32 + k) as usize])),
                                    );
                                    k = k + 1i32;
                                }
                            }
                            xb1 = (if (private[71i32 as usize] != 0u32) {
                                dot3_0(a1, 18i32, private)
                            } else {
                                0f32
                            });
                            xb2 = (if (private[72i32 as usize] != 0u32) {
                                dot3_0(a2, 21i32, private)
                            } else {
                                0f32
                            });
                        }
                        let mut z1 = 0f32;
                        let mut z2 = 0f32;
                        let mut gd = (if wok { ww } else { det });
                        if (if (private[71i32 as usize] != 0u32) {
                            (private[72i32 as usize] != 0u32)
                        } else {
                            false
                        }) {
                            z1 = (((mc * xb1) - (mb * xb2)) / gd);
                            z2 = (((ma * xb2) - (mb * xb1)) / gd);
                        } else {
                            if (private[71i32 as usize] != 0u32) {
                                z1 = (xb1 / ma);
                            } else {
                                if (private[72i32 as usize] != 0u32) {
                                    z2 = (xb2 / mc);
                                }
                            }
                        }
                        let mut mab = ((-z1) * f32::reinterpret(private[68i32 as usize]));
                        let mut mbb = (-((z1 * f32::reinterpret(private[69i32 as usize]))
                            + (z2 * f32::reinterpret(private[68i32 as usize]))));
                        let mut mcb = ((-z2) * f32::reinterpret(private[69i32 as usize]));
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(73i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(73i32 + k) as usize])
                                        + ((((2f32 * mab)
                                            * f32::reinterpret(private[(a1 + k) as usize]))
                                            - (mbb
                                                * f32::reinterpret(private[(a2 + k) as usize])))
                                            - (z1
                                                * f32::reinterpret(private[(dif + k) as usize])))),
                                );
                                private[(76i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(76i32 + k) as usize])
                                        + ((((2f32 * mcb)
                                            * f32::reinterpret(private[(a2 + k) as usize]))
                                            - (mbb
                                                * f32::reinterpret(private[(a1 + k) as usize])))
                                            + (z2
                                                * f32::reinterpret(private[(dif + k) as usize])))),
                                );
                                private[(91i32 + k) as usize] = u32::reinterpret(
                                    (((-z1) * f32::reinterpret(private[(a1 + k) as usize]))
                                        + (z2 * f32::reinterpret(private[(a2 + k) as usize]))),
                                );

                                k = k + 1i32;
                            }
                        }
                        {
                            let temp_38 = (gb + 3i32);
                            cross_6(a1, 73i32, temp_38, private)
                        };
                        {
                            let temp_39 = (gb + 9i32);
                            cross_6(a2, 76i32, temp_39, private)
                        };
                    }
                    c_result = br;
                    c_returned = true;
                }
            }
        }
    }
    c_result
}

#[cube]
fn plane_point_1(
    p1: i32,
    n: i32,
    c: i32,
    r: f32,
    pos: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) -> f32 {
    let mut dist =
        ((dot3_rn_1(c, n, storage_0, storage_1) - dot3_rn_1(p1, n, storage_0, storage_1)) - r);
    let mut hp = fma(0.5f32, dist, r);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_2[(pos + k) as usize] = u32::reinterpret(fma(
                (-f32::reinterpret(storage_1[(n + k) as usize])),
                hp,
                f32::reinterpret(storage_0[(c + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    dist
}

#[cube]
fn dot3_2(a: i32, b: i32, storage_0: &mut [u32]) -> f32 {
    (((f32::reinterpret(storage_0[a as usize]) * 0f32)
        + (f32::reinterpret(storage_0[(a + 1i32) as usize]) * 0f32))
        + (f32::reinterpret(storage_0[(a + 2i32) as usize]) * 0f32))
}

#[cube]
fn plane_capsule_frame_1(
    n: i32,
    axis: i32,
    fr: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) -> f32 {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut na = dot3_rn_0(n, axis, storage_0);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(fma(
                (-f32::reinterpret(storage_0[(n + k) as usize])),
                na,
                f32::reinterpret(storage_0[(axis + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    let mut bn = f32::sqrt(dot3_rn_0(0i32, 0i32, private));
    if (bn > 0f32) {
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[k as usize] =
                    u32::reinterpret((f32::reinterpret(private[k as usize]) / bn));
                k = k + 1i32;
            }
        }
    }
    if (bn < 0.5f32) {
        private[0i32 as usize] = u32::reinterpret(0f32);
        private[1i32 as usize] = u32::reinterpret(0f32);
        private[2i32 as usize] = u32::reinterpret(0f32);
        if (if ((-0.5f32) < f32::reinterpret(storage_0[(n + 1i32) as usize])) {
            (f32::reinterpret(storage_0[(n + 1i32) as usize]) < 0.5f32)
        } else {
            false
        }) {
            private[1i32 as usize] = u32::reinterpret(1f32);
        } else {
            private[2i32 as usize] = u32::reinterpret(1f32);
        }
    }
    cross_rn_0(n, 0i32, 3i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(fr + k) as usize] =
                u32::reinterpret(f32::reinterpret(storage_0[(n + k) as usize]));
            storage_1[(fr + (3i32 + k)) as usize] =
                u32::reinterpret(f32::reinterpret(private[k as usize]));
            storage_1[(fr + (6i32 + k)) as usize] =
                u32::reinterpret(f32::reinterpret(private[(3i32 + k) as usize]));
            k = k + 1i32;
        }
    }
    bn
}

#[cube]
fn capsule_end_1(
    p: i32,
    axis: i32,
    hl: f32,
    e: i32,
    ce: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    {
        let mut k = 0i32;
        while (k < 3i32) {
            let mut l = (f32::reinterpret(storage_1[(axis + k) as usize]) * hl);
            storage_1[(ce + k) as usize] = u32::reinterpret(
                (if (e == 0i32) {
                    (f32::reinterpret(storage_0[(p + k) as usize]) + l)
                } else {
                    (f32::reinterpret(storage_0[(p + k) as usize]) - l)
                }),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn plane_point_2(
    p1: i32,
    n: i32,
    c: i32,
    r: f32,
    pos: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) -> f32 {
    let mut dist = ((dot3_rn_0(c, n, storage_1) - dot3_rn_1(p1, n, storage_0, storage_1)) - r);
    let mut hp = fma(0.5f32, dist, r);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_2[(pos + k) as usize] = u32::reinterpret(fma(
                (-f32::reinterpret(storage_1[(n + k) as usize])),
                hp,
                f32::reinterpret(storage_1[(c + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    dist
}

#[cube]
fn cross_5(a: i32, b: i32, o: i32, storage_0: &mut [u32]) {
    storage_0[o as usize] = u32::reinterpret(
        ((0f32 * f32::reinterpret(storage_0[(b + 2i32) as usize]))
            - (0f32 * f32::reinterpret(storage_0[(b + 1i32) as usize]))),
    );
    storage_0[(o + 1i32) as usize] = u32::reinterpret(
        ((0f32 * f32::reinterpret(storage_0[b as usize]))
            - (0f32 * f32::reinterpret(storage_0[(b + 2i32) as usize]))),
    );
    storage_0[(o + 2i32) as usize] = u32::reinterpret(
        ((0f32 * f32::reinterpret(storage_0[(b + 1i32) as usize]))
            - (0f32 * f32::reinterpret(storage_0[b as usize]))),
    );
}

#[cube]
fn cross_6(a: i32, b: i32, o: i32, storage_0: &mut [u32]) {}

#[cube]
fn sphere_sphere_2(
    p1: i32,
    r1: f32,
    p2: i32,
    r2: f32,
    dist: i32,
    pos: i32,
    n: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) -> f32 {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[p2 as usize]) - f32::reinterpret(storage_0[p1 as usize])),
    );
    private[1i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(p2 + 1i32) as usize])
            - f32::reinterpret(storage_0[(p1 + 1i32) as usize])),
    );
    private[2i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(p2 + 2i32) as usize])
            - f32::reinterpret(storage_0[(p1 + 2i32) as usize])),
    );
    let mut d = f32::sqrt(dot3_rn_0(0i32, 0i32, private));
    if (d == 0f32) {
        storage_2[n as usize] = u32::reinterpret(1f32);
        storage_2[(n + 1i32) as usize] = u32::reinterpret(0f32);
        storage_2[(n + 2i32) as usize] = u32::reinterpret(0f32);
    } else {
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_2[(n + k) as usize] =
                    u32::reinterpret((f32::reinterpret(private[k as usize]) / d));
                k = k + 1i32;
            }
        }
    }
    storage_1[dist as usize] = u32::reinterpret((d - (r1 + r2)));
    let mut hp = fma(0.5f32, f32::reinterpret(storage_1[dist as usize]), r1);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(pos + k) as usize] = u32::reinterpret(fma(
                f32::reinterpret(storage_2[(n + k) as usize]),
                hp,
                f32::reinterpret(storage_0[(p1 + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    d
}

#[cube]
fn make_frame_vjp_0(fr: i32, frbar: i32, nbar: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(9usize);
    let private = private_mem.as_mut_slice();
    let mut n = fr;
    let mut b = (fr + 3i32);
    let mut cb = (frbar + 6i32);
    let mut ey = (if ((-0.5f32) < f32::reinterpret(storage_0[(n + 1i32) as usize])) {
        (f32::reinterpret(storage_0[(n + 1i32) as usize]) < 0.5f32)
    } else {
        false
    });
    let mut ne = (if ey {
        f32::reinterpret(storage_0[(n + 1i32) as usize])
    } else {
        f32::reinterpret(storage_0[(n + 2i32) as usize])
    });
    private[0i32 as usize] = u32::reinterpret(((-f32::reinterpret(storage_0[n as usize])) * ne));
    private[1i32 as usize] = u32::reinterpret(
        ((if ey { 1f32 } else { 0f32 }) - (f32::reinterpret(storage_0[(n + 1i32) as usize]) * ne)),
    );
    private[2i32 as usize] = u32::reinterpret(
        ((if ey { 0f32 } else { 1f32 }) - (f32::reinterpret(storage_0[(n + 2i32) as usize]) * ne)),
    );
    let mut beta = f32::sqrt(dot3_0(0i32, 0i32, private));
    cross_7(cb, n, 3i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(3i32 + k) as usize] =
                u32::reinterpret((f32::reinterpret(private[(3i32 + k) as usize]) + 0f32));
            k = k + 1i32;
        }
    }
    let mut bu = dot3_1(b, 3i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(
                ((f32::reinterpret(private[(3i32 + k) as usize])
                    - (f32::reinterpret(storage_0[(b + k) as usize]) * bu))
                    / beta),
            );
            k = k + 1i32;
        }
    }
    cross_8(b, cb, 6i32, storage_0, private);
    let mut nb = dot3_1(n, 0i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(nbar + k) as usize] = u32::reinterpret(
                ((0f32 + f32::reinterpret(private[(6i32 + k) as usize]))
                    - (ne * f32::reinterpret(private[k as usize]))),
            );
            k = k + 1i32;
        }
    }
    storage_1[(nbar + (if ey { 1i32 } else { 2i32 })) as usize] = u32::reinterpret(
        (f32::reinterpret(storage_1[(nbar + (if ey { 1i32 } else { 2i32 })) as usize]) - nb),
    );
}

#[cube]
fn cross_7(a: i32, b: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    storage_1[o as usize] = u32::reinterpret(
        ((0f32 * f32::reinterpret(storage_0[(b + 2i32) as usize]))
            - (0f32 * f32::reinterpret(storage_0[(b + 1i32) as usize]))),
    );
    storage_1[(o + 1i32) as usize] = u32::reinterpret(
        ((0f32 * f32::reinterpret(storage_0[b as usize]))
            - (0f32 * f32::reinterpret(storage_0[(b + 2i32) as usize]))),
    );
    storage_1[(o + 2i32) as usize] = u32::reinterpret(
        ((0f32 * f32::reinterpret(storage_0[(b + 1i32) as usize]))
            - (0f32 * f32::reinterpret(storage_0[b as usize]))),
    );
}

#[cube]
fn cross_8(a: i32, b: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    storage_1[o as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 1i32) as usize]) * 0f32)
            - (f32::reinterpret(storage_0[(a + 2i32) as usize]) * 0f32)),
    );
    storage_1[(o + 1i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 2i32) as usize]) * 0f32)
            - (f32::reinterpret(storage_0[a as usize]) * 0f32)),
    );
    storage_1[(o + 2i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[a as usize]) * 0f32)
            - (f32::reinterpret(storage_0[(a + 1i32) as usize]) * 0f32)),
    );
}

#[cube]
fn sphere_core_vjp_0(
    n: i32,
    nu: f32,
    dist: f32,
    r1: f32,
    dbar: f32,
    pbar: i32,
    nbar: i32,
    c1bar: i32,
    c2bar: i32,
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut hp = (r1 + (0.5f32 * dist));
    private[0i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(0f32);
    if (nu > 0f32) {
        let mut dt = (dbar + (0.5f32 * dot3_2(n, pbar, storage_0)));
        let mut kap = adj_kappa_0(nu);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[(3i32 + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(nbar + k) as usize]) + (hp * 0f32)),
                );
                k = k + 1i32;
            }
        }
        let mut nn = dot3_1(n, 3i32, storage_0, private);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[k as usize] = u32::reinterpret(
                    ((f32::reinterpret(storage_0[(n + k) as usize]) * dt)
                        + (kap
                            * (f32::reinterpret(private[(3i32 + k) as usize])
                                - (f32::reinterpret(storage_0[(n + k) as usize]) * nn)))),
                );
                k = k + 1i32;
            }
        }
    }
    {
        let mut k = 0i32;
        while (k < 3i32) {
            k = k + 1i32;
        }
    }
}

#[cube]
fn adj_kappa_0(nu: f32) -> f32 {
    (if (nu < 0.00100000005f32) {
        0f32
    } else {
        (1f32 / nu)
    })
}

#[cube]
fn segment_point_1(
    p1: i32,
    p2: i32,
    axis: i32,
    hl: f32,
    a: i32,
    ab: i32,
    ap: i32,
    gam: i32,
    t: i32,
    pt: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) -> f32 {
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(a + k) as usize] = u32::reinterpret(fma(
                (-f32::reinterpret(storage_1[(axis + k) as usize])),
                hl,
                f32::reinterpret(storage_0[(p2 + k) as usize]),
            ));
            storage_1[(ab + k) as usize] =
                u32::reinterpret(((2f32 * f32::reinterpret(storage_1[(axis + k) as usize])) * hl));
            storage_1[(ap + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(p1 + k) as usize])
                    - f32::reinterpret(storage_1[(a + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    storage_1[gam as usize] = u32::reinterpret((dot3_rn_0(ab, ab, storage_1) + 9.99999997e-7f32));
    let mut raw = (dot3_rn_0(ap, ab, storage_1) / f32::reinterpret(storage_1[gam as usize]));
    storage_1[t as usize] = u32::reinterpret(min(max(raw, 0f32), 1f32));
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(pt + k) as usize] = u32::reinterpret(fma(
                f32::reinterpret(storage_1[t as usize]),
                f32::reinterpret(storage_1[(ab + k) as usize]),
                f32::reinterpret(storage_1[(a + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    raw
}

#[cube]
fn sphere_sphere_3(
    p1: i32,
    r1: f32,
    p2: i32,
    r2: f32,
    dist: i32,
    pos: i32,
    n: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) -> f32 {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_1[p2 as usize]) - f32::reinterpret(storage_0[p1 as usize])),
    );
    private[1i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_1[(p2 + 1i32) as usize])
            - f32::reinterpret(storage_0[(p1 + 1i32) as usize])),
    );
    private[2i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_1[(p2 + 2i32) as usize])
            - f32::reinterpret(storage_0[(p1 + 2i32) as usize])),
    );
    let mut d = f32::sqrt(dot3_rn_0(0i32, 0i32, private));
    if (d == 0f32) {
        storage_1[n as usize] = u32::reinterpret(1f32);
        storage_1[(n + 1i32) as usize] = u32::reinterpret(0f32);
        storage_1[(n + 2i32) as usize] = u32::reinterpret(0f32);
    } else {
        {
            let mut k = 0i32;
            while (k < 3i32) {
                storage_1[(n + k) as usize] =
                    u32::reinterpret((f32::reinterpret(private[k as usize]) / d));
                k = k + 1i32;
            }
        }
    }
    storage_2[dist as usize] = u32::reinterpret((d - (r1 + r2)));
    let mut hp = fma(0.5f32, f32::reinterpret(storage_2[dist as usize]), r1);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_2[(pos + k) as usize] = u32::reinterpret(fma(
                f32::reinterpret(storage_1[(n + k) as usize]),
                hp,
                f32::reinterpret(storage_0[(p1 + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    d
}

#[cube]
fn sphere_core_vjp_1(
    n: i32,
    nu: f32,
    dist: f32,
    r1: f32,
    dbar: f32,
    pbar: i32,
    nbar: i32,
    c1bar: i32,
    c2bar: i32,
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut hp = (r1 + (0.5f32 * dist));
    private[0i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(0f32);
    if (nu > 0f32) {
        let mut dt = (dbar + (0.5f32 * dot3_2(n, pbar, storage_0)));
        let mut kap = adj_kappa_0(nu);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[(3i32 + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(nbar + k) as usize]) + (hp * 0f32)),
                );
                k = k + 1i32;
            }
        }
        let mut nn = dot3_1(n, 3i32, storage_0, private);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[k as usize] = u32::reinterpret(
                    ((f32::reinterpret(storage_0[(n + k) as usize]) * dt)
                        + (kap
                            * (f32::reinterpret(private[(3i32 + k) as usize])
                                - (f32::reinterpret(storage_0[(n + k) as usize]) * nn)))),
                );
                k = k + 1i32;
            }
        }
    }
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(c2bar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(c2bar + k) as usize])
                    + f32::reinterpret(private[k as usize])),
            );

            k = k + 1i32;
        }
    }
}

#[cube]
fn capcap_setup_1(
    p1: i32,
    q1: i32,
    hl1: f32,
    p2: i32,
    q2: i32,
    hl2: f32,
    c: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    {
        let temp_1 = (c + CAP_CAP_A1);
        zaxis_rn_0(q1, temp_1, storage_0, storage_1)
    };
    {
        let temp_2 = (c + CAP_CAP_A2);
        zaxis_rn_0(q2, temp_2, storage_0, storage_1)
    };
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[((c + CAP_CAP_A1) + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[((c + CAP_CAP_A1) + k) as usize]) * hl1),
            );
            storage_1[((c + CAP_CAP_A2) + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[((c + CAP_CAP_A2) + k) as usize]) * hl2),
            );
            storage_1[((c + CAP_CAP_DIF) + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(p1 + k) as usize])
                    - f32::reinterpret(storage_0[(p2 + k) as usize])),
            );
            k = k + 1i32;
        }
    }
    storage_1[(c + CAP_CAP_MA) as usize] = u32::reinterpret({
        let temp_3 = (c + CAP_CAP_A1);
        let temp_4 = (c + CAP_CAP_A1);
        dot3_rn_0(temp_3, temp_4, storage_1)
    });
    storage_1[(c + CAP_CAP_MB) as usize] = u32::reinterpret(
        (-{
            let temp_5 = (c + CAP_CAP_A1);
            let temp_6 = (c + CAP_CAP_A2);
            dot3_rn_0(temp_5, temp_6, storage_1)
        }),
    );
    storage_1[(c + CAP_CAP_MC) as usize] = u32::reinterpret({
        let temp_7 = (c + CAP_CAP_A2);
        let temp_8 = (c + CAP_CAP_A2);
        dot3_rn_0(temp_7, temp_8, storage_1)
    });
    storage_1[(c + CAP_CAP_U) as usize] = u32::reinterpret(
        (-{
            let temp_9 = (c + CAP_CAP_A1);
            let temp_10 = (c + CAP_CAP_DIF);
            dot3_rn_0(temp_9, temp_10, storage_1)
        }),
    );
    storage_1[(c + CAP_CAP_V) as usize] = u32::reinterpret({
        let temp_11 = (c + CAP_CAP_A2);
        let temp_12 = (c + CAP_CAP_DIF);
        dot3_rn_0(temp_11, temp_12, storage_1)
    });
    storage_1[(c + CAP_CAP_DET) as usize] = u32::reinterpret(fma(
        f32::reinterpret(storage_1[(c + CAP_CAP_MA) as usize]),
        f32::reinterpret(storage_1[(c + CAP_CAP_MC) as usize]),
        (-(f32::reinterpret(storage_1[(c + CAP_CAP_MB) as usize])
            * f32::reinterpret(storage_1[(c + CAP_CAP_MB) as usize]))),
    ));
}

#[cube]
fn capcap_core_1(
    p1: i32,
    p2: i32,
    c: i32,
    x1: f32,
    x2: f32,
    r1: f32,
    r2: f32,
    dist: i32,
    pos: i32,
    n: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
    storage_2: &mut [u32],
) -> f32 {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(fma(
                f32::reinterpret(storage_1[((c + CAP_CAP_A1) + k) as usize]),
                x1,
                f32::reinterpret(storage_0[(p1 + k) as usize]),
            ));
            private[(3i32 + k) as usize] = u32::reinterpret(fma(
                f32::reinterpret(storage_1[((c + CAP_CAP_A2) + k) as usize]),
                x2,
                f32::reinterpret(storage_0[(p2 + k) as usize]),
            ));
            k = k + 1i32;
        }
    }
    sphere_sphere_2(
        0i32, r1, 3i32, r2, dist, pos, n, private, storage_2, storage_1,
    )
}

#[cube]
fn adj_kappa_nu_0(nu: f32) -> f32 {
    (if (nu < 0.00100000005f32) { 0f32 } else { 1f32 })
}

#[cube]
fn sphere_core_vjp_2(
    n: i32,
    nu: f32,
    dist: f32,
    r1: f32,
    dbar: f32,
    pbar: i32,
    nbar: i32,
    c1bar: i32,
    c2bar: i32,
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut hp = (r1 + (0.5f32 * dist));
    private[0i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(0f32);
    if (nu > 0f32) {
        let mut dt = (dbar + (0.5f32 * dot3_2(n, pbar, storage_0)));
        let mut kap = adj_kappa_0(nu);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[(3i32 + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(nbar + k) as usize]) + (hp * 0f32)),
                );
                k = k + 1i32;
            }
        }
        let mut nn = dot3_1(n, 3i32, storage_0, private);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[k as usize] = u32::reinterpret(
                    ((f32::reinterpret(storage_0[(n + k) as usize]) * dt)
                        + (kap
                            * (f32::reinterpret(private[(3i32 + k) as usize])
                                - (f32::reinterpret(storage_0[(n + k) as usize]) * nn)))),
                );
                k = k + 1i32;
            }
        }
    }
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(c2bar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(c2bar + k) as usize])
                    + f32::reinterpret(private[k as usize])),
            );
            storage_0[(c1bar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(c1bar + k) as usize])
                    + (0f32 - f32::reinterpret(private[k as usize]))),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn contact_psi_vjp_0(
    Vv: i32,
    Va: i32,
    Vl: i32,
    fr: i32,
    mu: f32,
    dim: i32,
    zone: u32,
    d: f32,
    D: f32,
    dD: f32,
    k: f32,
    b: f32,
    imp: f32,
    dimp: f32,
    Wv: i32,
    Wa: i32,
    Wl: i32,
    dbar: i32,
    frbar: i32,
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(18usize);
    let private = private_mem.as_mut_slice();
    {
        let mut j = 0i32;
        while (j < 3i32) {
            private[j as usize] = u32::reinterpret({
                let temp_1 = (fr + (3i32 * j));
                dot3_0(temp_1, Vv, storage_0)
            });
            private[(3i32 + j) as usize] = u32::reinterpret({
                let temp_2 = (fr + (3i32 * j));
                dot3_0(temp_2, Va, storage_0)
            });
            private[(6i32 + j) as usize] = u32::reinterpret({
                let temp_3 = (fr + (3i32 * j));
                dot3_0(temp_3, Vl, storage_0)
            });
            j = j + 1i32;
        }
    }
    let mut g = ((k * imp) * d);
    let mut gd = (k * (imp + (dimp * d)));
    private[9i32 as usize] = u32::reinterpret(0f32);
    private[10i32 as usize] = u32::reinterpret(0f32);
    private[11i32 as usize] = u32::reinterpret(0f32);
    private[12i32 as usize] = u32::reinterpret(0f32);
    private[13i32 as usize] = u32::reinterpret(0f32);
    private[14i32 as usize] = u32::reinterpret(0f32);
    let mut db = 0f32;
    {
        let mut e = 0i32;
        while (e < 4i32) {
            let mut skip_temp_4 = false;
            if (if (!(((zone >> (e as u32)) & 1u32) != 0u32)) {
                true
            } else {
                (if (e > 0i32) { (dim != 3i32) } else { false })
            }) {
                skip_temp_4 = true;
            }
            if !skip_temp_4 {
                let mut t = (1i32 + (e >> 1i32));
                let mut sm = (if ((e & 1i32) != 0i32) { (-mu) } else { mu });
                let mut uv = f32::reinterpret(private[0i32 as usize]);
                let mut ua = f32::reinterpret(private[3i32 as usize]);
                let mut ul = f32::reinterpret(private[6i32 as usize]);
                if (dim == 3i32) {
                    uv = (uv + (sm * f32::reinterpret(private[t as usize])));
                    ua = (ua + (sm * f32::reinterpret(private[(3i32 + t) as usize])));
                    ul = (ul + (sm * f32::reinterpret(private[(6i32 + t) as usize])));
                }
                let mut x = ((ua + g) + (b * uv));
                let mut Dx = (D * x);
                let mut Dl = (D * ul);
                private[9i32 as usize] =
                    u32::reinterpret((f32::reinterpret(private[9i32 as usize]) + Dx));
                private[12i32 as usize] =
                    u32::reinterpret((f32::reinterpret(private[12i32 as usize]) + Dl));
                if (dim == 3i32) {
                    private[(9i32 + t) as usize] = u32::reinterpret(
                        (f32::reinterpret(private[(9i32 + t) as usize]) + (sm * Dx)),
                    );
                    private[(12i32 + t) as usize] = u32::reinterpret(
                        (f32::reinterpret(private[(12i32 + t) as usize]) + (sm * Dl)),
                    );
                }
                db = (db + (ul * ((dD * x) + (D * gd))));
            }
            e = e + 1i32;
        }
    }
    {
        let mut i = 0i32;
        while (i < 3i32) {
            storage_0[(Wl + i) as usize] = u32::reinterpret(
                (((f32::reinterpret(private[9i32 as usize])
                    * f32::reinterpret(storage_0[(fr + i) as usize]))
                    + (f32::reinterpret(private[10i32 as usize])
                        * f32::reinterpret(storage_0[(fr + (3i32 + i)) as usize])))
                    + (f32::reinterpret(private[11i32 as usize])
                        * f32::reinterpret(storage_0[(fr + (6i32 + i)) as usize]))),
            );
            storage_0[(Wa + i) as usize] = u32::reinterpret(
                (((f32::reinterpret(private[12i32 as usize])
                    * f32::reinterpret(storage_0[(fr + i) as usize]))
                    + (f32::reinterpret(private[13i32 as usize])
                        * f32::reinterpret(storage_0[(fr + (3i32 + i)) as usize])))
                    + (f32::reinterpret(private[14i32 as usize])
                        * f32::reinterpret(storage_0[(fr + (6i32 + i)) as usize]))),
            );
            storage_0[(Wv + i) as usize] =
                u32::reinterpret((b * f32::reinterpret(storage_0[(Wa + i) as usize])));
            i = i + 1i32;
        }
    }
    private[15i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[Va as usize]) + (b * f32::reinterpret(storage_0[Vv as usize]))),
    );
    private[16i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(Va + 1i32) as usize])
            + (b * f32::reinterpret(storage_0[(Vv + 1i32) as usize]))),
    );
    private[17i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(Va + 2i32) as usize])
            + (b * f32::reinterpret(storage_0[(Vv + 2i32) as usize]))),
    );
    {
        let mut j = 0i32;
        while (j < 3i32) {
            {
                let mut i = 0i32;
                while (i < 3i32) {
                    storage_0[(frbar + ((3i32 * j) + i)) as usize] = u32::reinterpret(
                        ((f32::reinterpret(private[(9i32 + j) as usize])
                            * f32::reinterpret(storage_0[(Vl + i) as usize]))
                            + (f32::reinterpret(private[(12i32 + j) as usize])
                                * f32::reinterpret(private[(15i32 + i) as usize]))),
                    );
                    i = i + 1i32;
                }
            }
            j = j + 1i32;
        }
    }
    storage_0[dbar as usize] = u32::reinterpret(db);
}

#[cube]
fn contact_pbar_motion_0(
    Wv: i32,
    Wa: i32,
    Wl: i32,
    Omv: i32,
    Oma: i32,
    Oml: i32,
    pbar: i32,
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(3usize);
    let private = private_mem.as_mut_slice();
    cross_2(Wv, Omv, 0i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(pbar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(pbar + k) as usize])
                    + f32::reinterpret(private[k as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_2(Wa, Oma, 0i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(pbar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(pbar + k) as usize])
                    + f32::reinterpret(private[k as usize])),
            );
            k = k + 1i32;
        }
    }
    cross_2(Wl, Oml, 0i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(pbar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(pbar + k) as usize])
                    + f32::reinterpret(private[k as usize])),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn adj_pair_geom_1(
    pair: i32,
    slot: i32,
    gx: i32,
    gq: i32,
    dist: i32,
    pos: i32,
    fr: i32,
    nu: i32,
    cot: i32,
    gb: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) -> i32 {
    let mut g1 = ((model[(TABLE_PWORD + pair) as usize] & 255u32) as i32);
    let mut g2 = (((model[(TABLE_PWORD + pair) as usize] >> (8i32 as u32)) & 255u32) as i32);
    {
        let temp_1 = (model[(TABLE_GTYPE + g1) as usize] as i32);
        let temp_2 = (model[(TABLE_GTYPE + g2) as usize] as i32);
        let temp_3 = (gx + (g1 * 3i32));
        let temp_4 = (gq + (g1 * 4i32));
        let temp_5 = (TABLE_GSIZE + (3i32 * g1));
        let temp_6 = (gx + (g2 * 3i32));
        let temp_7 = (gq + (g2 * 4i32));
        let temp_8 = (TABLE_GSIZE + (3i32 * g2));
        adj_contact_geom_1(
            temp_1, temp_2, slot, temp_3, temp_4, temp_5, temp_6, temp_7, temp_8, dist, pos, fr,
            nu, cot, gb, model, storage_0, storage_1,
        )
    }
}

#[cube]
fn adj_contact_geom_1(
    t1: i32,
    t2: i32,
    slot: i32,
    p1: i32,
    q1: i32,
    sz1: i32,
    p2: i32,
    q2: i32,
    sz2: i32,
    dist: i32,
    pos: i32,
    fr: i32,
    nu: i32,
    cot: i32,
    gb: i32,
    model: &[u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) -> i32 {
    let mut private_mem = Array::<u32>::new(94usize);
    let private = private_mem.as_mut_slice();
    let mut c_returned = false;
    let mut c_result = 0i32;
    let mut br = 0i32;
    storage_1[nu as usize] = u32::reinterpret(f32::reinterpret(2139095040i32));
    if (cot != NULL) {
        {
            let mut k = 0i32;
            while (k < 12i32) {
                storage_1[(gb + k) as usize] = u32::reinterpret(0f32);
                k = k + 1i32;
            }
        }
    }
    if (t1 == 0i32) {
        zaxis_rn_0(q1, 0i32, storage_0, private);
        if (t2 == 1i32) {
            storage_1[dist as usize] = u32::reinterpret({
                let temp_1 = f32::reinterpret(model[sz2 as usize]);
                plane_point_1(p1, 0i32, p2, temp_1, pos, storage_0, private, storage_1)
            });
            make_frame_1(0i32, fr, private, storage_1);
            if (!(if ((-0.5f32) < f32::reinterpret(private[1i32 as usize])) {
                (f32::reinterpret(private[1i32 as usize]) < 0.5f32)
            } else {
                false
            })) {
                br = (br | 16i32);
            }
            if (cot != NULL) {
                let mut pn = {
                    let temp_2 = (cot + 1i32);
                    dot3_1(0i32, temp_2, private, storage_1)
                };
                {
                    let mut k = 0i32;
                    while (k < 3i32) {
                        storage_1[(gb + (6i32 + k)) as usize] = u32::reinterpret(
                            (f32::reinterpret(storage_1[(cot + (1i32 + k)) as usize])
                                + (f32::reinterpret(private[k as usize])
                                    * (f32::reinterpret(storage_1[cot as usize]) - (0.5f32 * pn)))),
                        );
                        k = k + 1i32;
                    }
                }
            }
            c_result = br;
            c_returned = true;
        }
        if !c_returned {
            if (t2 != 2i32) {
                c_result = (-1i32);
                c_returned = true;
            }
            if !c_returned {
                zaxis_rn_0(q2, 3i32, storage_0, private);
                let mut bn = plane_capsule_frame_1(0i32, 3i32, fr, private, storage_1);
                let mut b = (fr + 3i32);
                if (bn < 0.5f32) {
                    br = (br | 8i32);
                    if (!(if ((-0.5f32) < f32::reinterpret(private[1i32 as usize])) {
                        (f32::reinterpret(private[1i32 as usize]) < 0.5f32)
                    } else {
                        false
                    })) {
                        br = (br | 16i32);
                    }
                }
                let mut sg = (if (slot == 0i32) { 1f32 } else { (-1f32) });
                {
                    let temp_3 = f32::reinterpret(model[(sz2 + 1i32) as usize]);
                    capsule_end_1(p2, 3i32, temp_3, slot, 6i32, storage_0, private)
                };
                storage_1[dist as usize] = u32::reinterpret({
                    let temp_4 = f32::reinterpret(model[sz2 as usize]);
                    plane_point_2(p1, 0i32, 6i32, temp_4, pos, storage_0, private, storage_1)
                });
                if (cot != NULL) {
                    let mut pn = {
                        let temp_5 = (cot + 1i32);
                        dot3_1(0i32, temp_5, private, storage_1)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            storage_1[(gb + (6i32 + k)) as usize] = u32::reinterpret(
                                (f32::reinterpret(storage_1[(cot + (1i32 + k)) as usize])
                                    + (f32::reinterpret(private[k as usize])
                                        * (f32::reinterpret(storage_1[cot as usize])
                                            - (0.5f32 * pn)))),
                            );
                            private[(9i32 + k) as usize] = u32::reinterpret(
                                ((sg * f32::reinterpret(model[(sz2 + 1i32) as usize]))
                                    * f32::reinterpret(storage_1[(gb + (6i32 + k)) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    if (!((br & 8i32) != 0i32)) {
                        {
                            let temp_6 = (cot + 10i32);
                            cross_0(temp_6, 0i32, 12i32, storage_1, private)
                        };
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(12i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(12i32 + k) as usize])
                                        + f32::reinterpret(storage_1[(cot + (7i32 + k)) as usize])),
                                );
                                k = k + 1i32;
                            }
                        }
                        let mut bu = dot3_1(b, 12i32, storage_1, private);
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(12i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(12i32 + k) as usize])
                                        - (f32::reinterpret(storage_1[(b + k) as usize]) * bu)),
                                );
                                k = k + 1i32;
                            }
                        }
                        let mut un = dot3_0(0i32, 12i32, private);
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(9i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(9i32 + k) as usize])
                                        + ((f32::reinterpret(private[(12i32 + k) as usize])
                                            - (f32::reinterpret(private[k as usize]) * un))
                                            / bn)),
                                );
                                k = k + 1i32;
                            }
                        }
                    }
                    {
                        let temp_7 = (gb + 9i32);
                        cross_2(3i32, 9i32, temp_7, private, storage_1)
                    };
                }
                c_result = br;
                c_returned = true;
            }
        }
    }
    if !c_returned {
        private[18i32 as usize] = u32::reinterpret(0f32);
        private[19i32 as usize] = u32::reinterpret(0f32);
        private[20i32 as usize] = u32::reinterpret(0f32);
        private[21i32 as usize] = u32::reinterpret(0f32);
        private[22i32 as usize] = u32::reinterpret(0f32);
        private[23i32 as usize] = u32::reinterpret(0f32);
        if (if (t1 == 1i32) { (t2 == 1i32) } else { false }) {
            storage_1[nu as usize] = u32::reinterpret({
                let temp_8 = f32::reinterpret(model[sz1 as usize]);
                let temp_9 = f32::reinterpret(model[sz2 as usize]);
                sphere_sphere_2(
                    p1, temp_8, p2, temp_9, dist, pos, 15i32, storage_0, storage_1, private,
                )
            });
            make_frame_1(15i32, fr, private, storage_1);
            if (!(if ((-0.5f32) < f32::reinterpret(private[16i32 as usize])) {
                (f32::reinterpret(private[16i32 as usize]) < 0.5f32)
            } else {
                false
            })) {
                br = (br | 16i32);
            }
            if (cot != NULL) {
                {
                    let temp_10 = (cot + 4i32);
                    make_frame_vjp_1(fr, temp_10, 24i32, storage_1, private)
                };
                {
                    let temp_11 = f32::reinterpret(storage_1[nu as usize]);
                    let temp_12 = f32::reinterpret(storage_1[dist as usize]);
                    let temp_13 = f32::reinterpret(model[sz1 as usize]);
                    let temp_14 = f32::reinterpret(storage_1[cot as usize]);
                    let temp_15 = (cot + 1i32);
                    let temp_16 = (gb + 6i32);
                    sphere_core_vjp_3(
                        15i32, temp_11, temp_12, temp_13, temp_14, temp_15, 24i32, gb, temp_16,
                        private, storage_1,
                    )
                };
            }
            c_result = br;
            c_returned = true;
        }
        if !c_returned {
            if (if (t1 == 1i32) { (t2 == 2i32) } else { false }) {
                zaxis_rn_0(q2, 27i32, storage_0, private);
                let mut raw = {
                    let temp_17 = f32::reinterpret(model[(sz2 + 1i32) as usize]);
                    segment_point_1(
                        p1, p2, 27i32, temp_17, 30i32, 33i32, 36i32, 42i32, 43i32, 39i32,
                        storage_0, private,
                    )
                };
                storage_1[nu as usize] = u32::reinterpret({
                    let temp_18 = f32::reinterpret(model[sz1 as usize]);
                    let temp_19 = f32::reinterpret(model[sz2 as usize]);
                    sphere_sphere_3(
                        p1, temp_18, 39i32, temp_19, dist, pos, 15i32, storage_0, private,
                        storage_1,
                    )
                });
                make_frame_1(15i32, fr, private, storage_1);
                if (!(if ((-0.5f32) < f32::reinterpret(private[16i32 as usize])) {
                    (f32::reinterpret(private[16i32 as usize]) < 0.5f32)
                } else {
                    false
                })) {
                    br = (br | 16i32);
                }
                let mut free_t = (if (raw >= 0f32) { (raw < 1f32) } else { false });
                if free_t {
                    br = (br | 2i32);
                }
                if (cot != NULL) {
                    {
                        let temp_20 = (cot + 4i32);
                        make_frame_vjp_1(fr, temp_20, 24i32, storage_1, private)
                    };
                    {
                        let temp_21 = f32::reinterpret(storage_1[nu as usize]);
                        let temp_22 = f32::reinterpret(storage_1[dist as usize]);
                        let temp_23 = f32::reinterpret(model[sz1 as usize]);
                        let temp_24 = f32::reinterpret(storage_1[cot as usize]);
                        let temp_25 = (cot + 1i32);
                        sphere_core_vjp_4(
                            15i32, temp_21, temp_22, temp_23, temp_24, temp_25, 24i32, gb, 21i32,
                            private, storage_1,
                        )
                    };
                    let mut tb = dot3_0(33i32, 21i32, private);
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(44i32 + k) as usize] =
                                u32::reinterpret(f32::reinterpret(private[(21i32 + k) as usize]));
                            private[(47i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[43i32 as usize])
                                    * f32::reinterpret(private[(21i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    if free_t {
                        let mut al = (tb / f32::reinterpret(private[42i32 as usize]));
                        let mut gm = (((-f32::reinterpret(private[43i32 as usize])) * tb)
                            / f32::reinterpret(private[42i32 as usize]));
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                storage_1[(gb + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(storage_1[(gb + k) as usize])
                                        + (al * f32::reinterpret(private[(33i32 + k) as usize]))),
                                );
                                private[(44i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(44i32 + k) as usize])
                                        - (al * f32::reinterpret(private[(33i32 + k) as usize]))),
                                );
                                private[(47i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(47i32 + k) as usize])
                                        + ((al * f32::reinterpret(private[(36i32 + k) as usize]))
                                            + ((2f32 * gm)
                                                * f32::reinterpret(
                                                    private[(33i32 + k) as usize],
                                                )))),
                                );
                                k = k + 1i32;
                            }
                        }
                    }
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            storage_1[(gb + (6i32 + k)) as usize] =
                                u32::reinterpret(f32::reinterpret(private[(44i32 + k) as usize]));
                            private[(50i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(model[(sz2 + 1i32) as usize])
                                    * ((2f32 * f32::reinterpret(private[(47i32 + k) as usize]))
                                        - f32::reinterpret(private[(44i32 + k) as usize]))),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_26 = (gb + 9i32);
                        cross_2(27i32, 50i32, temp_26, private, storage_1)
                    };
                }
                c_result = br;
                c_returned = true;
            }
            if !c_returned {
                if (if (t1 != 2i32) { true } else { (t2 != 2i32) }) {
                    c_result = (-1i32);
                    c_returned = true;
                }
                if !c_returned {
                    {
                        let temp_27 = f32::reinterpret(model[(sz1 + 1i32) as usize]);
                        let temp_28 = f32::reinterpret(model[(sz2 + 1i32) as usize]);
                        capcap_setup_1(p1, q1, temp_27, p2, q2, temp_28, 53i32, storage_0, private)
                    };
                    let mut a1 = (53i32 + CAP_CAP_A1);
                    let mut a2 = (53i32 + CAP_CAP_A2);
                    let mut dif = (53i32 + CAP_CAP_DIF);
                    let mut ma = f32::reinterpret(private[(53i32 + CAP_CAP_MA) as usize]);
                    let mut mb = f32::reinterpret(private[(53i32 + CAP_CAP_MB) as usize]);
                    let mut mc = f32::reinterpret(private[(53i32 + CAP_CAP_MC) as usize]);
                    let mut det = f32::reinterpret(private[(53i32 + CAP_CAP_DET) as usize]);
                    if (f32::abs(det) >= 1.0e-15f32) {
                        capcap_params_0(53i32, 68i32, 69i32, 71i32, 72i32, 70i32, private);
                    } else {
                        br = (br | 4i32);
                        capcap_candidate_0(53i32, slot, 68i32, 69i32, 71i32, 72i32, 70i32, private);
                    }
                    if (private[71i32 as usize] != 0u32) {
                        br = (br | 1i32);
                    }
                    if (private[72i32 as usize] != 0u32) {
                        br = (br | 2i32);
                    }
                    storage_1[nu as usize] = u32::reinterpret({
                        let temp_29 = f32::reinterpret(private[68i32 as usize]);
                        let temp_30 = f32::reinterpret(private[69i32 as usize]);
                        let temp_31 = f32::reinterpret(model[sz1 as usize]);
                        let temp_32 = f32::reinterpret(model[sz2 as usize]);
                        capcap_core_1(
                            p1, p2, 53i32, temp_29, temp_30, temp_31, temp_32, dist, pos, 15i32,
                            storage_0, private, storage_1,
                        )
                    });
                    make_frame_1(15i32, fr, private, storage_1);
                    if (!(if ((-0.5f32) < f32::reinterpret(private[16i32 as usize])) {
                        (f32::reinterpret(private[16i32 as usize]) < 0.5f32)
                    } else {
                        false
                    })) {
                        br = (br | 16i32);
                    }
                    if (cot != NULL) {
                        {
                            let temp_33 = (cot + 4i32);
                            make_frame_vjp_1(fr, temp_33, 24i32, storage_1, private)
                        };
                        let mut xb1 = 0f32;
                        let mut xb2 = 0f32;
                        cross_3(a1, a2, 79i32, private);
                        let mut ww = dot3_0(79i32, 79i32, private);
                        let mut wok = (ww > ((9.99999996e-13f32 * ma) * mc));
                        if (if (if (private[71i32 as usize] != 0u32) {
                            (private[72i32 as usize] != 0u32)
                        } else {
                            false
                        }) {
                            (ww < ((0.00120000006f32 * ma) * mc))
                        } else {
                            false
                        }) {
                            private[71i32 as usize] = ({
                                let temp_34 = false;
                                private[72i32 as usize] = (temp_34) as u32;
                                temp_34
                            }) as u32;
                        }
                        if (if (if (if (private[71i32 as usize] != 0u32) {
                            (private[72i32 as usize] != 0u32)
                        } else {
                            false
                        }) {
                            (f32::reinterpret(storage_1[nu as usize]) > 0f32)
                        } else {
                            false
                        }) {
                            wok
                        } else {
                            false
                        }) {
                            let mut pb = (cot + 1i32);
                            let mut hp = (f32::reinterpret(model[sz1 as usize])
                                + (0.5f32 * f32::reinterpret(storage_1[dist as usize])));
                            let mut dt = (f32::reinterpret(storage_1[cot as usize])
                                + (0.5f32 * dot3_1(15i32, pb, private, storage_1)));
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(82i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[(24i32 + k) as usize])
                                            + (hp
                                                * f32::reinterpret(storage_1[(pb + k) as usize]))),
                                    );
                                    k = k + 1i32;
                                }
                            }
                            let mut nt = dot3_0(15i32, 82i32, private);
                            let mut f = ({
                                let temp_35 = f32::reinterpret(storage_1[nu as usize]);
                                adj_kappa_nu_0(temp_35)
                            } * (1.0f32 / ww.sqrt()));
                            if (dot3_0(15i32, 79i32, private) < 0f32) {
                                f = (-f);
                            }
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(82i32 + k) as usize] = u32::reinterpret(
                                        (f * (f32::reinterpret(private[(82i32 + k) as usize])
                                            - (f32::reinterpret(private[(15i32 + k) as usize])
                                                * nt))),
                                    );
                                    k = k + 1i32;
                                }
                            }
                            cross_3(a2, 82i32, 85i32, private);
                            cross_3(82i32, a1, 88i32, private);
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(21i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[(15i32 + k) as usize]) * dt),
                                    );
                                    private[(18i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(storage_1[(pb + k) as usize])
                                            - f32::reinterpret(private[(21i32 + k) as usize])),
                                    );
                                    private[(73i32 + k) as usize] = u32::reinterpret(
                                        ((f32::reinterpret(private[68i32 as usize])
                                            * f32::reinterpret(private[(18i32 + k) as usize]))
                                            + f32::reinterpret(private[(85i32 + k) as usize])),
                                    );
                                    private[(76i32 + k) as usize] = u32::reinterpret(
                                        ((f32::reinterpret(private[69i32 as usize])
                                            * f32::reinterpret(private[(21i32 + k) as usize]))
                                            + f32::reinterpret(private[(88i32 + k) as usize])),
                                    );
                                    k = k + 1i32;
                                }
                            }
                            xb1 = dot3_1(a1, pb, private, storage_1);
                            xb2 = 0f32;
                        } else {
                            {
                                let temp_36 = f32::reinterpret(storage_1[nu as usize]);
                                let temp_37 = f32::reinterpret(storage_1[dist as usize]);
                                let temp_38 = f32::reinterpret(model[sz1 as usize]);
                                let temp_39 = f32::reinterpret(storage_1[cot as usize]);
                                let temp_40 = (cot + 1i32);
                                sphere_core_vjp_5(
                                    15i32, temp_36, temp_37, temp_38, temp_39, temp_40, 24i32,
                                    18i32, 21i32, private, storage_1,
                                )
                            };
                            {
                                let mut k = 0i32;
                                while (k < 3i32) {
                                    private[(73i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[68i32 as usize])
                                            * f32::reinterpret(private[(18i32 + k) as usize])),
                                    );
                                    private[(76i32 + k) as usize] = u32::reinterpret(
                                        (f32::reinterpret(private[69i32 as usize])
                                            * f32::reinterpret(private[(21i32 + k) as usize])),
                                    );
                                    k = k + 1i32;
                                }
                            }
                            xb1 = (if (private[71i32 as usize] != 0u32) {
                                dot3_0(a1, 18i32, private)
                            } else {
                                0f32
                            });
                            xb2 = (if (private[72i32 as usize] != 0u32) {
                                dot3_0(a2, 21i32, private)
                            } else {
                                0f32
                            });
                        }
                        let mut z1 = 0f32;
                        let mut z2 = 0f32;
                        let mut gd = (if wok { ww } else { det });
                        if (if (private[71i32 as usize] != 0u32) {
                            (private[72i32 as usize] != 0u32)
                        } else {
                            false
                        }) {
                            z1 = (((mc * xb1) - (mb * xb2)) / gd);
                            z2 = (((ma * xb2) - (mb * xb1)) / gd);
                        } else {
                            if (private[71i32 as usize] != 0u32) {
                                z1 = (xb1 / ma);
                            } else {
                                if (private[72i32 as usize] != 0u32) {
                                    z2 = (xb2 / mc);
                                }
                            }
                        }
                        let mut mab = ((-z1) * f32::reinterpret(private[68i32 as usize]));
                        let mut mbb = (-((z1 * f32::reinterpret(private[69i32 as usize]))
                            + (z2 * f32::reinterpret(private[68i32 as usize]))));
                        let mut mcb = ((-z2) * f32::reinterpret(private[69i32 as usize]));
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(73i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(73i32 + k) as usize])
                                        + ((((2f32 * mab)
                                            * f32::reinterpret(private[(a1 + k) as usize]))
                                            - (mbb
                                                * f32::reinterpret(private[(a2 + k) as usize])))
                                            - (z1
                                                * f32::reinterpret(private[(dif + k) as usize])))),
                                );
                                private[(76i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(76i32 + k) as usize])
                                        + ((((2f32 * mcb)
                                            * f32::reinterpret(private[(a2 + k) as usize]))
                                            - (mbb
                                                * f32::reinterpret(private[(a1 + k) as usize])))
                                            + (z2
                                                * f32::reinterpret(private[(dif + k) as usize])))),
                                );
                                private[(91i32 + k) as usize] = u32::reinterpret(
                                    (((-z1) * f32::reinterpret(private[(a1 + k) as usize]))
                                        + (z2 * f32::reinterpret(private[(a2 + k) as usize]))),
                                );
                                storage_1[(gb + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(18i32 + k) as usize])
                                        + f32::reinterpret(private[(91i32 + k) as usize])),
                                );
                                storage_1[(gb + (6i32 + k)) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(21i32 + k) as usize])
                                        - f32::reinterpret(private[(91i32 + k) as usize])),
                                );
                                k = k + 1i32;
                            }
                        }
                        {
                            let temp_41 = (gb + 3i32);
                            cross_2(a1, 73i32, temp_41, private, storage_1)
                        };
                        {
                            let temp_42 = (gb + 9i32);
                            cross_2(a2, 76i32, temp_42, private, storage_1)
                        };
                    }
                    c_result = br;
                    c_returned = true;
                }
            }
        }
    }
    c_result
}

#[cube]
fn make_frame_vjp_1(fr: i32, frbar: i32, nbar: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(9usize);
    let private = private_mem.as_mut_slice();
    let mut n = fr;
    let mut b = (fr + 3i32);
    let mut cb = (frbar + 6i32);
    let mut ey = (if ((-0.5f32) < f32::reinterpret(storage_0[(n + 1i32) as usize])) {
        (f32::reinterpret(storage_0[(n + 1i32) as usize]) < 0.5f32)
    } else {
        false
    });
    let mut ne = (if ey {
        f32::reinterpret(storage_0[(n + 1i32) as usize])
    } else {
        f32::reinterpret(storage_0[(n + 2i32) as usize])
    });
    private[0i32 as usize] = u32::reinterpret(((-f32::reinterpret(storage_0[n as usize])) * ne));
    private[1i32 as usize] = u32::reinterpret(
        ((if ey { 1f32 } else { 0f32 }) - (f32::reinterpret(storage_0[(n + 1i32) as usize]) * ne)),
    );
    private[2i32 as usize] = u32::reinterpret(
        ((if ey { 0f32 } else { 1f32 }) - (f32::reinterpret(storage_0[(n + 2i32) as usize]) * ne)),
    );
    let mut beta = f32::sqrt(dot3_0(0i32, 0i32, private));
    cross_2(cb, n, 3i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[(3i32 + k) as usize] = u32::reinterpret(
                (f32::reinterpret(private[(3i32 + k) as usize])
                    + f32::reinterpret(storage_0[(frbar + (3i32 + k)) as usize])),
            );
            k = k + 1i32;
        }
    }
    let mut bu = dot3_1(b, 3i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            private[k as usize] = u32::reinterpret(
                ((f32::reinterpret(private[(3i32 + k) as usize])
                    - (f32::reinterpret(storage_0[(b + k) as usize]) * bu))
                    / beta),
            );
            k = k + 1i32;
        }
    }
    cross_2(b, cb, 6i32, storage_0, private);
    let mut nb = dot3_1(n, 0i32, storage_0, private);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(nbar + k) as usize] = u32::reinterpret(
                ((f32::reinterpret(storage_0[(frbar + k) as usize])
                    + f32::reinterpret(private[(6i32 + k) as usize]))
                    - (ne * f32::reinterpret(private[k as usize]))),
            );
            k = k + 1i32;
        }
    }
    storage_1[(nbar + (if ey { 1i32 } else { 2i32 })) as usize] = u32::reinterpret(
        (f32::reinterpret(storage_1[(nbar + (if ey { 1i32 } else { 2i32 })) as usize]) - nb),
    );
}

#[cube]
fn sphere_core_vjp_3(
    n: i32,
    nu: f32,
    dist: f32,
    r1: f32,
    dbar: f32,
    pbar: i32,
    nbar: i32,
    c1bar: i32,
    c2bar: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut hp = (r1 + (0.5f32 * dist));
    private[0i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(0f32);
    if (nu > 0f32) {
        let mut dt = (dbar + (0.5f32 * dot3_1(n, pbar, storage_0, storage_1)));
        let mut kap = adj_kappa_0(nu);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[(3i32 + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(nbar + k) as usize])
                        + (hp * f32::reinterpret(storage_1[(pbar + k) as usize]))),
                );
                k = k + 1i32;
            }
        }
        let mut nn = dot3_1(n, 3i32, storage_0, private);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[k as usize] = u32::reinterpret(
                    ((f32::reinterpret(storage_0[(n + k) as usize]) * dt)
                        + (kap
                            * (f32::reinterpret(private[(3i32 + k) as usize])
                                - (f32::reinterpret(storage_0[(n + k) as usize]) * nn)))),
                );
                k = k + 1i32;
            }
        }
    }
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(c2bar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[(c2bar + k) as usize])
                    + f32::reinterpret(private[k as usize])),
            );
            storage_1[(c1bar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[(c1bar + k) as usize])
                    + (f32::reinterpret(storage_1[(pbar + k) as usize])
                        - f32::reinterpret(private[k as usize]))),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn sphere_core_vjp_4(
    n: i32,
    nu: f32,
    dist: f32,
    r1: f32,
    dbar: f32,
    pbar: i32,
    nbar: i32,
    c1bar: i32,
    c2bar: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut hp = (r1 + (0.5f32 * dist));
    private[0i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(0f32);
    if (nu > 0f32) {
        let mut dt = (dbar + (0.5f32 * dot3_1(n, pbar, storage_0, storage_1)));
        let mut kap = adj_kappa_0(nu);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[(3i32 + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(nbar + k) as usize])
                        + (hp * f32::reinterpret(storage_1[(pbar + k) as usize]))),
                );
                k = k + 1i32;
            }
        }
        let mut nn = dot3_1(n, 3i32, storage_0, private);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[k as usize] = u32::reinterpret(
                    ((f32::reinterpret(storage_0[(n + k) as usize]) * dt)
                        + (kap
                            * (f32::reinterpret(private[(3i32 + k) as usize])
                                - (f32::reinterpret(storage_0[(n + k) as usize]) * nn)))),
                );
                k = k + 1i32;
            }
        }
    }
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(c2bar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(c2bar + k) as usize])
                    + f32::reinterpret(private[k as usize])),
            );
            storage_1[(c1bar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[(c1bar + k) as usize])
                    + (f32::reinterpret(storage_1[(pbar + k) as usize])
                        - f32::reinterpret(private[k as usize]))),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn sphere_core_vjp_5(
    n: i32,
    nu: f32,
    dist: f32,
    r1: f32,
    dbar: f32,
    pbar: i32,
    nbar: i32,
    c1bar: i32,
    c2bar: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    let mut hp = (r1 + (0.5f32 * dist));
    private[0i32 as usize] = u32::reinterpret(0f32);
    private[1i32 as usize] = u32::reinterpret(0f32);
    private[2i32 as usize] = u32::reinterpret(0f32);
    if (nu > 0f32) {
        let mut dt = (dbar + (0.5f32 * dot3_1(n, pbar, storage_0, storage_1)));
        let mut kap = adj_kappa_0(nu);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[(3i32 + k) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[(nbar + k) as usize])
                        + (hp * f32::reinterpret(storage_1[(pbar + k) as usize]))),
                );
                k = k + 1i32;
            }
        }
        let mut nn = dot3_1(n, 3i32, storage_0, private);
        {
            let mut k = 0i32;
            while (k < 3i32) {
                private[k as usize] = u32::reinterpret(
                    ((f32::reinterpret(storage_0[(n + k) as usize]) * dt)
                        + (kap
                            * (f32::reinterpret(private[(3i32 + k) as usize])
                                - (f32::reinterpret(storage_0[(n + k) as usize]) * nn)))),
                );
                k = k + 1i32;
            }
        }
    }
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_0[(c2bar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(c2bar + k) as usize])
                    + f32::reinterpret(private[k as usize])),
            );
            storage_0[(c1bar + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(c1bar + k) as usize])
                    + (f32::reinterpret(storage_1[(pbar + k) as usize])
                        - f32::reinterpret(private[k as usize]))),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn geom_to_body_vjp_0(
    xg: i32,
    Xb: i32,
    xbar: i32,
    tbar: i32,
    fbar_b: i32,
    tbar_b: i32,
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(6usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[xg as usize]) - f32::reinterpret(storage_0[Xb as usize])),
    );
    private[1i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(xg + 1i32) as usize])
            - f32::reinterpret(storage_0[(Xb + 1i32) as usize])),
    );
    private[2i32 as usize] = u32::reinterpret(
        (f32::reinterpret(storage_0[(xg + 2i32) as usize])
            - f32::reinterpret(storage_0[(Xb + 2i32) as usize])),
    );
    cross_1(0i32, xbar, 3i32, private, storage_1);
    {
        let mut k = 0i32;
        while (k < 3i32) {
            storage_1[(fbar_b + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[(fbar_b + k) as usize])
                    + f32::reinterpret(storage_1[(xbar + k) as usize])),
            );
            storage_1[(tbar_b + k) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_1[(tbar_b + k) as usize])
                    + (f32::reinterpret(storage_1[(tbar + k) as usize])
                        + f32::reinterpret(private[(3i32 + k) as usize]))),
            );
            k = k + 1i32;
        }
    }
}

#[cube]
fn adj_tree_up_0(
    s: i32,
    lam: i32,
    ny: i32,
    lane: i32,
    gpu_adj_ua: &mut [u32],
    model: &[u32],
    storage_0: &mut [u32],
) {
    let mut private_mem = Array::<u32>::new(54usize);
    let private = private_mem.as_mut_slice();
    let mut b = lane;
    let mut d = (if (b < 31i32) {
        (model[(TABLE_DEPTH + b) as usize] as i32)
    } else {
        (-1i32)
    });
    let mut p = (if (b < 31i32) {
        (model[(TABLE_PARENT + b) as usize] as i32)
    } else {
        0i32
    });
    {
        let mut L = 11i32;
        while (L >= 1i32) {
            if (d == L) {
                {
                    let mut k = 0i32;
                    while (k < 3i32) {
                        private[k as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_BW) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        private[(3i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_BAL) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        private[(6i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_BA) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        private[(9i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_BAL2) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        private[(12i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_BA2) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        private[(15i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_BWL) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        private[(18i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_BVL) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        private[(21i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_BWY) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        private[(24i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_BVY) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        private[(27i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_FB) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        private[(30i32 + k) as usize] = u32::reinterpret(f32::reinterpret(
                            gpu_adj_ua[(((storage_0[(s + ADJ_TB) as usize] as i32) + (b * 3i32))
                                + k) as usize],
                        ));
                        k = k + 1i32;
                    }
                }
                let mut Wb = ((s + ADJ_W) + (b * 3i32));
                {
                    let mut i = 0i32;
                    while (i < (model[(TABLE_NCHILD + b) as usize] as i32)) {
                        let mut c = (model[(TABLE_CHILD + ((3i32 * b) + i)) as usize] as i32);
                        let mut vc = f32::reinterpret(
                            storage_0[((s + ADJ_V) + (model[(TABLE_DADR + c) as usize] as i32))
                                as usize],
                        );
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(39i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(
                                        storage_0[(((s + ADJ_X) + (c * 3i32)) + k) as usize],
                                    ) - f32::reinterpret(
                                        storage_0[(((s + ADJ_X) + (b * 3i32)) + k) as usize],
                                    )),
                                );
                                private[(42i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(
                                        storage_0[(((s + ADJ_Z) + (c * 3i32)) + k) as usize],
                                    ) * vc),
                                );
                                k = k + 1i32;
                            }
                        }
                        let mut cW = ((storage_0[(s + ADJ_BW) as usize] as i32) + (c * 3i32));
                        let mut cAL = ((storage_0[(s + ADJ_BAL) as usize] as i32) + (c * 3i32));
                        let mut cA = ((storage_0[(s + ADJ_BA) as usize] as i32) + (c * 3i32));
                        cross_9(42i32, cAL, 33i32, gpu_adj_ua, private);
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[k as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[k as usize])
                                        + (f32::reinterpret(gpu_adj_ua[(cW + k) as usize])
                                            + f32::reinterpret(private[(33i32 + k) as usize]))),
                                );
                                k = k + 1i32;
                            }
                        }
                        cross_0(Wb, 39i32, 36i32, storage_0, private);
                        cross_9(36i32, cA, 33i32, gpu_adj_ua, private);
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[k as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[k as usize])
                                        + f32::reinterpret(private[(33i32 + k) as usize])),
                                );
                                k = k + 1i32;
                            }
                        }
                        cross_10(cA, Wb, 36i32, gpu_adj_ua, storage_0, private);
                        cross_3(39i32, 36i32, 33i32, private);
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[k as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[k as usize])
                                        + f32::reinterpret(private[(33i32 + k) as usize])),
                                );
                                k = k + 1i32;
                            }
                        }
                        cross_9(39i32, cA, 33i32, gpu_adj_ua, private);
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(3i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(3i32 + k) as usize])
                                        + (f32::reinterpret(gpu_adj_ua[(cAL + k) as usize])
                                            + f32::reinterpret(private[(33i32 + k) as usize]))),
                                );
                                private[(6i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(6i32 + k) as usize])
                                        + f32::reinterpret(gpu_adj_ua[(cA + k) as usize])),
                                );
                                k = k + 1i32;
                            }
                        }
                        {
                            let temp_1 = ((storage_0[(s + ADJ_BA2) as usize] as i32) + (c * 3i32));
                            cross_9(39i32, temp_1, 33i32, gpu_adj_ua, private)
                        };
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(9i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(9i32 + k) as usize])
                                        + (f32::reinterpret(
                                            gpu_adj_ua[(((storage_0[(s + ADJ_BAL2) as usize]
                                                as i32)
                                                + (c * 3i32))
                                                + k)
                                                as usize],
                                        ) + f32::reinterpret(private[(33i32 + k) as usize]))),
                                );
                                private[(12i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(12i32 + k) as usize])
                                        + f32::reinterpret(
                                            gpu_adj_ua[(((storage_0[(s + ADJ_BA2) as usize]
                                                as i32)
                                                + (c * 3i32))
                                                + k)
                                                as usize],
                                        )),
                                );
                                k = k + 1i32;
                            }
                        }
                        {
                            let temp_2 = ((storage_0[(s + ADJ_BVL) as usize] as i32) + (c * 3i32));
                            cross_9(39i32, temp_2, 33i32, gpu_adj_ua, private)
                        };
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(15i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(15i32 + k) as usize])
                                        + (f32::reinterpret(
                                            gpu_adj_ua[(((storage_0[(s + ADJ_BWL) as usize]
                                                as i32)
                                                + (c * 3i32))
                                                + k)
                                                as usize],
                                        ) + f32::reinterpret(private[(33i32 + k) as usize]))),
                                );
                                private[(18i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(18i32 + k) as usize])
                                        + f32::reinterpret(
                                            gpu_adj_ua[(((storage_0[(s + ADJ_BVL) as usize]
                                                as i32)
                                                + (c * 3i32))
                                                + k)
                                                as usize],
                                        )),
                                );
                                k = k + 1i32;
                            }
                        }
                        {
                            let temp_3 = ((storage_0[(s + ADJ_BVY) as usize] as i32) + (c * 3i32));
                            cross_9(39i32, temp_3, 33i32, gpu_adj_ua, private)
                        };
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(21i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(21i32 + k) as usize])
                                        + (f32::reinterpret(
                                            gpu_adj_ua[(((storage_0[(s + ADJ_BWY) as usize]
                                                as i32)
                                                + (c * 3i32))
                                                + k)
                                                as usize],
                                        ) + f32::reinterpret(private[(33i32 + k) as usize]))),
                                );
                                private[(24i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(24i32 + k) as usize])
                                        + f32::reinterpret(
                                            gpu_adj_ua[(((storage_0[(s + ADJ_BVY) as usize]
                                                as i32)
                                                + (c * 3i32))
                                                + k)
                                                as usize],
                                        )),
                                );
                                k = k + 1i32;
                            }
                        }
                        {
                            let temp_4 = ((storage_0[(s + ADJ_FB) as usize] as i32) + (c * 3i32));
                            cross_9(39i32, temp_4, 33i32, gpu_adj_ua, private)
                        };
                        {
                            let mut k = 0i32;
                            while (k < 3i32) {
                                private[(27i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(27i32 + k) as usize])
                                        + (f32::reinterpret(
                                            gpu_adj_ua[(((storage_0[(s + ADJ_FB) as usize] as i32)
                                                + (c * 3i32))
                                                + k)
                                                as usize],
                                        ) - f32::reinterpret(
                                            storage_0[((((s + 1132i32) + ADJ_RB) + (c * 3i32)) + k)
                                                as usize],
                                        ))),
                                );
                                private[(30i32 + k) as usize] = u32::reinterpret(
                                    (f32::reinterpret(private[(30i32 + k) as usize])
                                        + (f32::reinterpret(
                                            gpu_adj_ua[(((storage_0[(s + ADJ_TB) as usize] as i32)
                                                + (c * 3i32))
                                                + k)
                                                as usize],
                                        ) + f32::reinterpret(private[(33i32 + k) as usize]))),
                                );
                                k = k + 1i32;
                            }
                        }
                        i = i + 1i32;
                    }
                }
                if (b >= 2i32) {
                    let mut i = (model[(TABLE_DADR + b) as usize] as i32);
                    let mut z = ((s + ADJ_Z) + (b * 3i32));
                    let mut Wp = ((s + ADJ_W) + (p * 3i32));
                    let mut qd = f32::reinterpret(storage_0[((s + ADJ_V) + i) as usize]);
                    cross_2(Wp, z, 33i32, storage_0, private);
                    storage_0[(((s + 1132i32) + ADJ_PV) + i) as usize] = u32::reinterpret(
                        (f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PV) + i) as usize])
                            + (dot3_1(z, 0i32, storage_0, private) + dot3_0(3i32, 33i32, private))),
                    );
                    cross_1(3i32, Wp, 33i32, private, storage_0);
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(45i32 + k) as usize] = u32::reinterpret(
                                (((((qd
                                    * (f32::reinterpret(private[k as usize])
                                        + f32::reinterpret(private[(33i32 + k) as usize])))
                                    + (f32::reinterpret(storage_0[((s + ADJ_A) + i) as usize])
                                        * f32::reinterpret(private[(3i32 + k) as usize])))
                                    + (f32::reinterpret(storage_0[((s + ADJ_AT) + i) as usize])
                                        * f32::reinterpret(private[(9i32 + k) as usize])))
                                    + (f32::reinterpret(storage_0[(lam + i) as usize])
                                        * f32::reinterpret(private[(15i32 + k) as usize])))
                                    + (f32::reinterpret(storage_0[(ny + i) as usize])
                                        * f32::reinterpret(private[(21i32 + k) as usize]))),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_5 = ((s + ADJ_AL) + (p * 3i32));
                        cross_1(6i32, temp_5, 48i32, private, storage_0)
                    };
                    cross_1(6i32, Wp, 36i32, private, storage_0);
                    cross_1(36i32, Wp, 33i32, private, storage_0);
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(48i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(48i32 + k) as usize])
                                    + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_6 = ((s + ADJ_AL2) + (p * 3i32));
                        cross_1(12i32, temp_6, 33i32, private, storage_0)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(48i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(48i32 + k) as usize])
                                    + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_7 = ((s + ADJ_WL) + (p * 3i32));
                        cross_1(18i32, temp_7, 33i32, private, storage_0)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(48i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(48i32 + k) as usize])
                                    + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_8 = ((s + ADJ_WY) + (p * 3i32));
                        cross_1(24i32, temp_8, 33i32, private, storage_0)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(48i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(48i32 + k) as usize])
                                    + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    cross_0(z, 45i32, 33i32, storage_0, private);
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(30i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(30i32 + k) as usize])
                                    + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            private[(27i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(27i32 + k) as usize])
                                    + f32::reinterpret(private[(48i32 + k) as usize])),
                            );
                            storage_0[((((s + 1132i32) + ADJ_RB) + (b * 3i32)) + k) as usize] =
                                u32::reinterpret(f32::reinterpret(private[(48i32 + k) as usize]));
                            k = k + 1i32;
                        }
                    }
                    storage_0[(((s + 1132i32) + ADJ_PQ) + i) as usize] = u32::reinterpret(
                        (f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PQ) + i) as usize])
                            + dot3_1(z, 30i32, storage_0, private)),
                    );
                } else {
                    {
                        let temp_9 = ((s + ADJ_BODY_Q) + (1i32 * 4i32));
                        qrot_inv_3(temp_9, 0i32, 51i32, storage_0, private)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            storage_0[(((s + 1132i32) + ADJ_PV) + (3i32 + k)) as usize] =
                                u32::reinterpret(
                                    (f32::reinterpret(
                                        storage_0[(((s + 1132i32) + ADJ_PV) + (3i32 + k)) as usize],
                                    ) + f32::reinterpret(private[(51i32 + k) as usize])),
                                );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_10 = ((s + ADJ_W) + (1i32 * 3i32));
                        cross_0(temp_10, 0i32, 33i32, storage_0, private)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(30i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(30i32 + k) as usize])
                                    + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_11 = ((s + ADJ_AL) + (1i32 * 3i32));
                        cross_0(temp_11, 3i32, 33i32, storage_0, private)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(30i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(30i32 + k) as usize])
                                    + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_12 = ((s + ADJ_AL2) + (1i32 * 3i32));
                        cross_0(temp_12, 9i32, 33i32, storage_0, private)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(30i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(30i32 + k) as usize])
                                    + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_13 = ((s + ADJ_WL) + (1i32 * 3i32));
                        cross_0(temp_13, 15i32, 33i32, storage_0, private)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(30i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(30i32 + k) as usize])
                                    + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_14 = ((s + ADJ_WY) + (1i32 * 3i32));
                        cross_0(temp_14, 21i32, 33i32, storage_0, private)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            private[(30i32 + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(private[(30i32 + k) as usize])
                                    + f32::reinterpret(private[(33i32 + k) as usize])),
                            );
                            k = k + 1i32;
                        }
                    }
                    {
                        let temp_15 = ((s + ADJ_BODY_Q) + (1i32 * 4i32));
                        qrot_inv_3(temp_15, 30i32, 51i32, storage_0, private)
                    };
                    {
                        let mut k = 0i32;
                        while (k < 3i32) {
                            storage_0[(((s + 1132i32) + ADJ_PQ) + k) as usize] = u32::reinterpret(
                                (f32::reinterpret(
                                    storage_0[(((s + 1132i32) + ADJ_PQ) + k) as usize],
                                ) + f32::reinterpret(private[(27i32 + k) as usize])),
                            );
                            storage_0[(((s + 1132i32) + ADJ_PQ) + (3i32 + k)) as usize] =
                                u32::reinterpret(
                                    (f32::reinterpret(
                                        storage_0[(((s + 1132i32) + ADJ_PQ) + (3i32 + k)) as usize],
                                    ) + f32::reinterpret(private[(51i32 + k) as usize])),
                                );
                            k = k + 1i32;
                        }
                    }
                }
                {
                    let mut k = 0i32;
                    while (k < 3i32) {
                        gpu_adj_ua[(((storage_0[(s + ADJ_BW) as usize] as i32) + (b * 3i32)) + k)
                            as usize] = u32::reinterpret(f32::reinterpret(private[k as usize]));
                        gpu_adj_ua[(((storage_0[(s + ADJ_BAL) as usize] as i32) + (b * 3i32)) + k)
                            as usize] =
                            u32::reinterpret(f32::reinterpret(private[(3i32 + k) as usize]));
                        gpu_adj_ua[(((storage_0[(s + ADJ_BA) as usize] as i32) + (b * 3i32)) + k)
                            as usize] =
                            u32::reinterpret(f32::reinterpret(private[(6i32 + k) as usize]));
                        gpu_adj_ua[(((storage_0[(s + ADJ_BAL2) as usize] as i32) + (b * 3i32)) + k)
                            as usize] =
                            u32::reinterpret(f32::reinterpret(private[(9i32 + k) as usize]));
                        gpu_adj_ua[(((storage_0[(s + ADJ_BA2) as usize] as i32) + (b * 3i32)) + k)
                            as usize] =
                            u32::reinterpret(f32::reinterpret(private[(12i32 + k) as usize]));
                        gpu_adj_ua[(((storage_0[(s + ADJ_BWL) as usize] as i32) + (b * 3i32)) + k)
                            as usize] =
                            u32::reinterpret(f32::reinterpret(private[(15i32 + k) as usize]));
                        gpu_adj_ua[(((storage_0[(s + ADJ_BVL) as usize] as i32) + (b * 3i32)) + k)
                            as usize] =
                            u32::reinterpret(f32::reinterpret(private[(18i32 + k) as usize]));
                        gpu_adj_ua[(((storage_0[(s + ADJ_BWY) as usize] as i32) + (b * 3i32)) + k)
                            as usize] =
                            u32::reinterpret(f32::reinterpret(private[(21i32 + k) as usize]));
                        gpu_adj_ua[(((storage_0[(s + ADJ_BVY) as usize] as i32) + (b * 3i32)) + k)
                            as usize] =
                            u32::reinterpret(f32::reinterpret(private[(24i32 + k) as usize]));
                        gpu_adj_ua[(((storage_0[(s + ADJ_FB) as usize] as i32) + (b * 3i32)) + k)
                            as usize] =
                            u32::reinterpret(f32::reinterpret(private[(27i32 + k) as usize]));
                        gpu_adj_ua[(((storage_0[(s + ADJ_TB) as usize] as i32) + (b * 3i32)) + k)
                            as usize] =
                            u32::reinterpret(f32::reinterpret(private[(30i32 + k) as usize]));
                        k = k + 1i32;
                    }
                }
            }
            sync_cube();
            L = L - 1i32;
        }
    }
}

#[cube]
fn cross_9(a: i32, b: i32, o: i32, gpu_adj_ua: &mut [u32], storage_0: &mut [u32]) {
    storage_0[o as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(gpu_adj_ua[(b + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 2i32) as usize])
                * f32::reinterpret(gpu_adj_ua[(b + 1i32) as usize]))),
    );
    storage_0[(o + 1i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(gpu_adj_ua[b as usize]))
            - (f32::reinterpret(storage_0[a as usize])
                * f32::reinterpret(gpu_adj_ua[(b + 2i32) as usize]))),
    );
    storage_0[(o + 2i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(storage_0[a as usize])
            * f32::reinterpret(gpu_adj_ua[(b + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(a + 1i32) as usize])
                * f32::reinterpret(gpu_adj_ua[b as usize]))),
    );
}

#[cube]
fn cross_10(
    a: i32,
    b: i32,
    o: i32,
    gpu_adj_ua: &mut [u32],
    storage_0: &mut [u32],
    storage_1: &mut [u32],
) {
    storage_1[o as usize] = u32::reinterpret(
        ((f32::reinterpret(gpu_adj_ua[(a + 1i32) as usize])
            * f32::reinterpret(storage_0[(b + 2i32) as usize]))
            - (f32::reinterpret(gpu_adj_ua[(a + 2i32) as usize])
                * f32::reinterpret(storage_0[(b + 1i32) as usize]))),
    );
    storage_1[(o + 1i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(gpu_adj_ua[(a + 2i32) as usize])
            * f32::reinterpret(storage_0[b as usize]))
            - (f32::reinterpret(gpu_adj_ua[a as usize])
                * f32::reinterpret(storage_0[(b + 2i32) as usize]))),
    );
    storage_1[(o + 2i32) as usize] = u32::reinterpret(
        ((f32::reinterpret(gpu_adj_ua[a as usize])
            * f32::reinterpret(storage_0[(b + 1i32) as usize]))
            - (f32::reinterpret(gpu_adj_ua[(a + 1i32) as usize])
                * f32::reinterpret(storage_0[b as usize]))),
    );
}

#[cube]
fn qrot_inv_3(q: i32, v: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(4usize);
    let private = private_mem.as_mut_slice();
    private[0i32 as usize] = u32::reinterpret(f32::reinterpret(storage_0[q as usize]));
    private[1i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 1i32) as usize])));
    private[2i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 2i32) as usize])));
    private[3i32 as usize] = u32::reinterpret((-f32::reinterpret(storage_0[(q + 3i32) as usize])));
    qrot_9(0i32, v, o, private, storage_1);
}

#[cube]
fn qrot_9(q: i32, v: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut tx = (2f32
        * ((f32::reinterpret(storage_0[(q + 2i32) as usize])
            * f32::reinterpret(storage_1[(v + 2i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize])
                * f32::reinterpret(storage_1[(v + 1i32) as usize]))));
    let mut ty = (2f32
        * ((f32::reinterpret(storage_0[(q + 3i32) as usize])
            * f32::reinterpret(storage_1[v as usize]))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize])
                * f32::reinterpret(storage_1[(v + 2i32) as usize]))));
    let mut tz = (2f32
        * ((f32::reinterpret(storage_0[(q + 1i32) as usize])
            * f32::reinterpret(storage_1[(v + 1i32) as usize]))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize])
                * f32::reinterpret(storage_1[v as usize]))));
    storage_1[o as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[v as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tx))
            + (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tz))
            - (f32::reinterpret(storage_0[(q + 3i32) as usize]) * ty)),
    );
    storage_1[(o + 1i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[(v + 1i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * ty))
            + (f32::reinterpret(storage_0[(q + 3i32) as usize]) * tx))
            - (f32::reinterpret(storage_0[(q + 1i32) as usize]) * tz)),
    );
    storage_1[(o + 2i32) as usize] = u32::reinterpret(
        (((f32::reinterpret(storage_1[(v + 2i32) as usize])
            + (f32::reinterpret(storage_0[q as usize]) * tz))
            + (f32::reinterpret(storage_0[(q + 1i32) as usize]) * ty))
            - (f32::reinterpret(storage_0[(q + 2i32) as usize]) * tx)),
    );
}

#[cube]
fn adj_compose_0(s: i32, lane: i32, model: &[u32], storage_0: &mut [u32]) {
    let mut private_mem = Array::<u32>::new(8usize);
    let private = private_mem.as_mut_slice();
    {
        let mut i = (6i32 + lane);
        while (i < 35i32) {
            let mut lt = lam_unclamped_0(s, i, storage_0);
            let mut kl = (f32::reinterpret(model[(TABLE_KP + i) as usize]) * lt);
            storage_0[(((s + 1132i32) + ADJ_PQ) + i) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PQ) + i) as usize]) + kl),
            );
            storage_0[(((s + 1132i32) + ADJ_PV) + i) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PV) + i) as usize])
                    + (f32::reinterpret(model[(TABLE_KV + i) as usize])
                        * f32::reinterpret(storage_0[((s + ADJ_LAM) + i) as usize]))),
            );
            storage_0[((s + ADJ_UBAR) + (i - 6i32)) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[((s + ADJ_UBAR) + (i - 6i32)) as usize]) + kl),
            );
            i = (i + 32i32);
        }
    }
    sync_cube();
    {
        let mut i = lane;
        while (i < 35i32) {
            if (i < 3i32) {
                storage_0[((s + ADJ_QBAR) + i) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[((s + ADJ_QBAR) + i) as usize])
                        - f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PQ) + i) as usize])),
                );
            } else {
                if (i >= 6i32) {
                    storage_0[((s + ADJ_QBAR) + (i + 1i32)) as usize] = u32::reinterpret(
                        (f32::reinterpret(storage_0[((s + ADJ_QBAR) + (i + 1i32)) as usize])
                            - f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PQ) + i) as usize])),
                    );
                }
            }
            storage_0[((s + ADJ_VBAR) + i) as usize] = u32::reinterpret(
                (f32::reinterpret(storage_0[((s + ADJ_VBAR) + i) as usize])
                    - f32::reinterpret(storage_0[(((s + 1132i32) + ADJ_PV) + i) as usize])),
            );
            i = (i + 32i32);
        }
    }
    if (lane == 0i32) {
        private[0i32 as usize] = u32::reinterpret(0f32);
        private[1i32 as usize] = u32::reinterpret(f32::reinterpret(
            storage_0[(((s + 1132i32) + ADJ_PQ) + 3i32) as usize],
        ));
        private[2i32 as usize] = u32::reinterpret(f32::reinterpret(
            storage_0[(((s + 1132i32) + ADJ_PQ) + 4i32) as usize],
        ));
        private[3i32 as usize] = u32::reinterpret(f32::reinterpret(
            storage_0[(((s + 1132i32) + ADJ_PQ) + 5i32) as usize],
        ));
        {
            let temp_1 = ((s + ADJ_Q) + 3i32);
            qmul_2(temp_1, 0i32, 4i32, storage_0, private)
        };
        {
            let mut k = 0i32;
            while (k < 4i32) {
                storage_0[((s + ADJ_QBAR) + (3i32 + k)) as usize] = u32::reinterpret(
                    (f32::reinterpret(storage_0[((s + ADJ_QBAR) + (3i32 + k)) as usize])
                        - (2f32 * f32::reinterpret(private[(4i32 + k) as usize]))),
                );
                k = k + 1i32;
            }
        }
    }
    sync_cube();
}

#[cube]
fn lam_unclamped_0(s: i32, i: i32, storage_0: &mut [u32]) -> f32 {
    (if (if (i >= 6i32) {
        (!(((storage_0[((s + ADJ_CLAMP) + (i >> 5i32)) as usize] >> ((i & 31i32) as u32)) & 1u32)
            != 0u32))
    } else {
        false
    }) {
        f32::reinterpret(storage_0[((s + ADJ_LAM) + i) as usize])
    } else {
        0f32
    })
}

#[cube]
fn qmul_2(a: i32, b: i32, o: i32, storage_0: &mut [u32], storage_1: &mut [u32]) {
    let mut w = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(storage_1[b as usize]))
        - (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_1[(b + 1i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_1[(b + 2i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(storage_1[(b + 3i32) as usize])));
    let mut x = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(storage_1[(b + 1i32) as usize]))
        + (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_1[b as usize])))
        + (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_1[(b + 3i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(storage_1[(b + 2i32) as usize])));
    let mut y = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(storage_1[(b + 2i32) as usize]))
        - (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_1[(b + 3i32) as usize])))
        + (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_1[b as usize])))
        + (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(storage_1[(b + 1i32) as usize])));
    let mut z = ((((f32::reinterpret(storage_0[a as usize])
        * f32::reinterpret(storage_1[(b + 3i32) as usize]))
        + (f32::reinterpret(storage_0[(a + 1i32) as usize])
            * f32::reinterpret(storage_1[(b + 2i32) as usize])))
        - (f32::reinterpret(storage_0[(a + 2i32) as usize])
            * f32::reinterpret(storage_1[(b + 1i32) as usize])))
        + (f32::reinterpret(storage_0[(a + 3i32) as usize])
            * f32::reinterpret(storage_1[b as usize])));
    storage_1[o as usize] = u32::reinterpret(w);
    storage_1[(o + 1i32) as usize] = u32::reinterpret(x);
    storage_1[(o + 2i32) as usize] = u32::reinterpret(y);
    storage_1[(o + 3i32) as usize] = u32::reinterpret(z);
}
