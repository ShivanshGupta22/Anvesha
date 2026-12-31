/* Real offline Web Worker Dijkstra over Anvexa gzipped phone packs (T39/T41).
 * Supports v1 (7-col) and v2 (vehicle_s_or_neg1, slope_pct) edge schemas,
 * step-free slope cap, atomic CacheStorage updates, and Node parity exports.
 * Zero external URLs.
 */
'use strict';

const PACK_CACHE_PREFIX = 'anvexa-pack-';
const PACK_META_PREFIX = 'anvexa-pack-meta-';
const PACK_STAGING_PREFIX = 'anvexa-pack-staging-';
const ACTIVE_POINTER_URL = '/__anvexa_active_pack_version.json';
const DEFAULT_MAX_SLOPE_PCT = 8.0;
const PRIVACY_NOTE = 'Location stays on device; nothing is logged';

// Compact flag bits matching src/anvexa/phone_pack.py
const FLAG_STEPS = 1;
const FLAG_LIT = 2;
const FLAG_UNLIT = 4;
const FLAG_UNDERPASS = 8;
const FLAG_RIVER_BRIDGE = 16;
const FLAG_DRY_FLYOVER = 32;
const FLAG_MAIN_ROAD = 64;

// Offline rider profile rules (all evaluated on-device over the single compact pack).
const RIDER_PROFILES = {
  fastest: {
    stepFree: false,
    maxSlopePct: DEFAULT_MAX_SLOPE_PCT,
    wellLitSafe: false,
    unlitMult: 1.0,
    unknownLitMult: 1.0,
    nonMainMult: 1.0,
    walkMult: 1.0,
    transferMult: 1.0,
    boardPenaltyS: 0,
    amberMult: 1.0,
    redMult: 1.0,
  },
  step_free: {
    stepFree: true,
    maxSlopePct: DEFAULT_MAX_SLOPE_PCT,
    wellLitSafe: false,
    unlitMult: 1.0,
    unknownLitMult: 1.0,
    nonMainMult: 1.0,
    walkMult: 1.0,
    transferMult: 1.0,
    boardPenaltyS: 0,
    amberMult: 1.0,
    redMult: 1.0,
  },
  safety_proxy: {
    stepFree: false,
    maxSlopePct: DEFAULT_MAX_SLOPE_PCT,
    wellLitSafe: true,
    unlitMult: 3.5,
    unknownLitMult: 1.6,
    nonMainMult: 1.0,
    walkMult: 1.0,
    transferMult: 1.0,
    boardPenaltyS: 0,
    amberMult: 1.0,
    redMult: 1.0,
  },
  woman: {
    stepFree: false,
    maxSlopePct: DEFAULT_MAX_SLOPE_PCT,
    wellLitSafe: true,
    unlitMult: 4.0,
    unknownLitMult: 1.25,
    nonMainMult: 1.6,
    walkMult: 1.0,
    transferMult: 1.3,
    boardPenaltyS: 0,
    amberMult: 1.15,
    redMult: 1.5,
  },
  senior: {
    stepFree: true,
    maxSlopePct: 5.0,
    wellLitSafe: false,
    unlitMult: 1.0,
    unknownLitMult: 1.0,
    nonMainMult: 1.0,
    walkMult: 1.35,
    transferMult: 1.35,
    boardPenaltyS: 120,
    amberMult: 1.3,
    redMult: 2.0,
  },
  pregnant: {
    stepFree: true,
    maxSlopePct: 4.0,
    wellLitSafe: false,
    unlitMult: 1.0,
    unknownLitMult: 1.0,
    nonMainMult: 1.0,
    walkMult: 1.4,
    transferMult: 1.4,
    boardPenaltyS: 150,
    amberMult: 1.6,
    redMult: 3.5,
  },
  child: {
    stepFree: true,
    maxSlopePct: 6.0,
    wellLitSafe: true,
    unlitMult: 2.2,
    unknownLitMult: 1.0,
    nonMainMult: 1.25,
    walkMult: 1.2,
    transferMult: 1.25,
    boardPenaltyS: 60,
    amberMult: 1.25,
    redMult: 2.2,
  },
  wheelchair: {
    stepFree: true,
    maxSlopePct: 5.0,
    wellLitSafe: false,
    unlitMult: 1.0,
    unknownLitMult: 1.0,
    nonMainMult: 1.0,
    walkMult: 1.15,
    transferMult: 1.2,
    boardPenaltyS: 60,
    amberMult: 1.2,
    redMult: 1.8,
  },
};

function resolveProfileConfig(requestedProfile, stepFreeFlag, wellLitSafeFlag, maxSlopeOverride) {
  const key = requestedProfile && Object.prototype.hasOwnProperty.call(RIDER_PROFILES, requestedProfile)
    ? requestedProfile
    : (stepFreeFlag ? 'step_free' : (wellLitSafeFlag ? 'safety_proxy' : 'fastest'));
  const base = RIDER_PROFILES[key];
  const hasSlopeOverride = maxSlopeOverride !== undefined && maxSlopeOverride !== null && Number.isFinite(Number(maxSlopeOverride));
  return {
    profile: key,
    stepFree: Boolean(base.stepFree || stepFreeFlag),
    maxSlopePct: hasSlopeOverride ? Number(maxSlopeOverride) : base.maxSlopePct,
    wellLitSafe: Boolean(base.wellLitSafe || wellLitSafeFlag),
    unlitMult: base.wellLitSafe || !wellLitSafeFlag ? base.unlitMult : 3.5,
    unknownLitMult: base.wellLitSafe || !wellLitSafeFlag ? base.unknownLitMult : 1.6,
    nonMainMult: base.nonMainMult,
    walkMult: base.walkMult,
    transferMult: base.transferMult,
    boardPenaltyS: base.boardPenaltyS,
    amberMult: base.amberMult,
    redMult: base.redMult,
  };
}

let pack = null;

class MinHeap {
  constructor() { this.items = []; }
  get size() { return this.items.length; }
  push(dist, node) {
    const a = this.items;
    a.push([dist, node]);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p][0] <= a[i][0]) break;
      const t = a[p]; a[p] = a[i]; a[i] = t;
      i = p;
    }
  }
  pop() {
    const a = this.items;
    if (a.length === 0) return null;
    const top = a[0];
    const last = a.pop();
    if (a.length > 0) {
      a[0] = last;
      let i = 0;
      const n = a.length;
      while (true) {
        let s = i;
        const l = i * 2 + 1;
        const r = l + 1;
        if (l < n && a[l][0] < a[s][0]) s = l;
        if (r < n && a[r][0] < a[s][0]) s = r;
        if (s === i) break;
        const t = a[i]; a[i] = a[s]; a[s] = t;
        i = s;
      }
    }
    return top;
  }
}

function parseSchemaIndices(edgeSchema) {
  const idx = {
    u: 0,
    v: 1,
    walk: 2,
    transit: 3,
    layer: 4,
    flags: 5,
    hand: 6,
    vehicle: 7,
    slope: 8,
    rpid: -1,
  };
  if (Array.isArray(edgeSchema) && edgeSchema.length > 0) {
    const find = (names, fallback) => {
      for (const name of names) {
        const pos = edgeSchema.indexOf(name);
        if (pos >= 0) return pos;
      }
      return fallback;
    };
    idx.u = find(['u'], 0);
    idx.v = find(['v'], 1);
    idx.walk = find(['walk_s_or_neg1', 'walk_s'], 2);
    idx.transit = find(['transit_s_or_neg1', 'transit_s'], 3);
    idx.layer = find(['layer'], 4);
    idx.flags = find(['compact_flags', 'flags'], 5);
    idx.hand = find(['hand_m'], 6);
    idx.vehicle = find(['vehicle_s_or_neg1', 'vehicle_s'], -1);
    idx.slope = find(['slope_pct', 'max_slope_pct'], -1);
    idx.rpid = find(['route_pattern_id', 'rpid'], -1);
  }
  return idx;
}

function parsePackEdge(edge, schemaIdx) {
  const si = schemaIdx || parseSchemaIndices(null);
  const isBlank = (val) => val === null || val === undefined || (typeof val === 'string' && val.trim() === '');
  const numOrNeg1 = (val) => {
    if (isBlank(val)) return -1;
    const n = Number(val);
    return Number.isFinite(n) ? n : -1;
  };
  const numOrNaN = (val) => {
    if (isBlank(val)) return NaN;
    const n = Number(val);
    return Number.isNaN(n) ? NaN : n;
  };
  if (edge && !Array.isArray(edge) && typeof edge === 'object') {
    const ws = edge.walk_s !== undefined ? edge.walk_s : (edge.walk_s_or_neg1 !== undefined ? edge.walk_s_or_neg1 : -1);
    const ts = edge.transit_s !== undefined ? edge.transit_s : (edge.transit_s_or_neg1 !== undefined ? edge.transit_s_or_neg1 : -1);
    const vs = edge.vehicle_s !== undefined ? edge.vehicle_s : (edge.vehicle_s_or_neg1 !== undefined ? edge.vehicle_s_or_neg1 : -1);
    const hm = numOrNaN(edge.hand_m);
    const sl = numOrNaN(edge.slope_pct);
    const rpRaw = edge.route_pattern_id !== undefined ? edge.route_pattern_id : edge.rpid;
    const rp = numOrNeg1(rpRaw);
    return {
      u: Number(edge.u),
      v: Number(edge.v),
      walk_s: numOrNeg1(ws),
      transit_s: numOrNeg1(ts),
      layer: isBlank(edge.layer) ? 0 : Number(edge.layer),
      flags: Number(edge.compact_flags !== undefined ? edge.compact_flags : (isBlank(edge.flags) ? 0 : edge.flags)),
      hand_m: hm,
      vehicle_s: numOrNeg1(vs),
      slope_pct: sl,
      route_pattern_id: rp,
    };
  }
  const vehVal = si.vehicle >= 0 && si.vehicle < edge.length ? numOrNeg1(edge[si.vehicle]) : -1;
  const slopeVal = si.slope >= 0 && si.slope < edge.length ? numOrNaN(edge[si.slope]) : NaN;
  const rpidVal = si.rpid >= 0 && si.rpid < edge.length ? numOrNeg1(edge[si.rpid]) : -1;
  return {
    u: Number(edge[si.u]),
    v: Number(edge[si.v]),
    walk_s: numOrNeg1(edge[si.walk]),
    transit_s: numOrNeg1(edge[si.transit]),
    layer: si.layer >= 0 && si.layer < edge.length && !isBlank(edge[si.layer]) ? Number(edge[si.layer]) : 0,
    flags: si.flags >= 0 && si.flags < edge.length && !isBlank(edge[si.flags]) ? Number(edge[si.flags]) : 0,
    hand_m: si.hand >= 0 && si.hand < edge.length ? numOrNaN(edge[si.hand]) : NaN,
    vehicle_s: vehVal,
    slope_pct: slopeVal,
    route_pattern_id: rpidVal,
  };
}

function computeEdgeWeight(walkS, transitS, flags, opts) {
  const o = opts || {};
  const travelMode = o.travelMode === 'vehicle' ? 'vehicle' : 'walk_transit';
  const layerVal = o.layer === undefined ? 0 : Number(o.layer);
  const stageM = Number(o.stageM || 0);
  const wellLitSafe = Boolean(o.wellLitSafe);
  const stepFree = Boolean(o.stepFree);
  const maxSlopePct = Number.isFinite(Number(o.maxSlopePct)) ? Number(o.maxSlopePct) : DEFAULT_MAX_SLOPE_PCT;
  const handM = o.handM === undefined ? NaN : Number(o.handM);
  const slopePct = o.slopePct === undefined ? NaN : Number(o.slopePct);
  const vehicleS = o.vehicleS === undefined ? -1 : Number(o.vehicleS);
  const allowVehicle = Boolean(o.allowVehicle);

  const isOverrideOpen = Boolean(o.overrideOpen);
  if (stageM > 0 && !isOverrideOpen) {
    if ((flags & FLAG_UNDERPASS) !== 0 && stageM >= 0.25) return -1;
    if ((flags & FLAG_DRY_FLYOVER) === 0 && !Number.isNaN(handM) && handM <= stageM) return -1;
  }

  if (travelMode === 'vehicle') {
    if (layerVal !== 1) return -1;
    if (Number.isNaN(vehicleS) || vehicleS < 0) return -1;
    return vehicleS < 0.001 ? 0.001 : vehicleS;
  }

  const pcfg = o.profileCfg || null;
  const effectiveStepFree = pcfg ? pcfg.stepFree : stepFree;
  const effectiveMaxSlope = pcfg ? pcfg.maxSlopePct : maxSlopePct;
  const isWalkLike = layerVal === 0 || layerVal === 6;
  if (effectiveStepFree && isWalkLike) {
    if ((flags & FLAG_STEPS) !== 0) return -1;
    // V12: null/NaN slope (e.g., bridges/tunnels without OSM incline) is treated as `unknown`
    // and NOT dropped unless explicit STEPS or a steep known slope exceeds maxSlopePct.
    if (!Number.isNaN(slopePct) && Math.abs(slopePct) > effectiveMaxSlope) return -1;
  }

  let w = walkS;
  if (w < 0 && transitS >= 0) w = transitS;
  else if (w >= 0 && transitS >= 0 && transitS < w) w = transitS;
  if (w < 0 && allowVehicle && vehicleS >= 0) w = vehicleS;
  if (w < 0 || Number.isNaN(w)) return -1;
  if (w < 0.001) w = 0.001;

  const isTransitRide = layerVal === 2 || layerVal === 3;
  const isBoard = layerVal === 4;
  if (pcfg) {
    if (isWalkLike) {
      w *= layerVal === 6 ? pcfg.transferMult : pcfg.walkMult;
      if (pcfg.wellLitSafe) {
        if ((flags & FLAG_UNLIT) !== 0) w *= pcfg.unlitMult;
        else if ((flags & FLAG_LIT) === 0) {
          w *= pcfg.unknownLitMult;
          if (pcfg.nonMainMult > 1.0 && o.hasMainRoad && (flags & FLAG_MAIN_ROAD) === 0) {
            w *= pcfg.nonMainMult;
          }
        }
      }
      if (o.isLocalDark) {
        w *= pcfg.wellLitSafe ? 3.5 : 1.4;
      }
      if (o.isLocalCrowded) {
        w *= pcfg.redMult > 1.0 ? Math.max(1.8, pcfg.redMult) : 1.6;
      }
    } else if (isBoard && pcfg.boardPenaltyS > 0) {
      w += pcfg.boardPenaltyS;
    } else if (isTransitRide) {
      const cr = o.crowding;
      if (cr === 'red' && pcfg.redMult > 1.0) w *= pcfg.redMult;
      else if (cr === 'amber' && pcfg.amberMult > 1.0) w *= pcfg.amberMult;
    }
  } else if (wellLitSafe && isWalkLike) {
    if ((flags & FLAG_UNLIT) !== 0) w *= 3.5;
    else if ((flags & FLAG_LIT) === 0) w *= 1.6;
  }
  return w;
}

function nodeHasModeEdge(graph, u, travelMode) {
  if (!graph || !graph.head) return true;
  for (let e = graph.head[u]; e !== -1; e = graph.next[e]) {
    if (travelMode === 'vehicle') {
      if (graph.layer[e] === 1 && graph.vehS[e] >= 0) return true;
    } else if (graph.walkS[e] >= 0 || graph.trS[e] >= 0) {
      return true;
    }
  }
  return false;
}

function nearestNodeInArrays(xs, ys, lon, lat, graph, travelMode) {
  const cosLat = Math.cos((lat * Math.PI) / 180);
  let best = -1;
  let bestD = Infinity;
  let fallback = -1;
  let fallbackD = Infinity;
  const checkMode = Boolean(graph && graph.head && (travelMode === 'vehicle' || travelMode === 'walk_transit'));
  for (let i = 0; i < xs.length; i++) {
    const dx = (xs[i] - lon) * cosLat;
    const dy = ys[i] - lat;
    const d = dx * dx + dy * dy;
    if (d < fallbackD) { fallbackD = d; fallback = i; }
    if (d < bestD && (!checkMode || nodeHasModeEdge(graph, i, travelMode))) {
      bestD = d;
      best = i;
    }
  }
  return best >= 0 ? best : fallback;
}

function buildGraphFromParsed({ cityId, manifest, nodes, facilities, edgeChunks, mapChunks, busSegMap, routeMeta }) {
  const nNodes = Number(nodes.n);
  const declaredEdges = Number(manifest.edges_count || 0);
  let totalEdges = declaredEdges;
  if (!totalEdges && Array.isArray(edgeChunks)) {
    totalEdges = edgeChunks.reduce((acc, c) => acc + ((c && c.edges && c.edges.length) || 0), 0);
  }
  const head = new Int32Array(nNodes).fill(-1);
  const next = new Int32Array(totalEdges);
  const to = new Int32Array(totalEdges);
  // Float64Array preserves exact IEEE-754 parity with Python np.float64 weights (<= 1e-6 s).
  const walkS = new Float64Array(totalEdges);
  const trS = new Float64Array(totalEdges);
  const vehS = new Float64Array(totalEdges).fill(-1);
  const flags = new Uint8Array(totalEdges);
  const layer = new Uint8Array(totalEdges);
  const handM = new Float32Array(totalEdges).fill(NaN);
  const slopePct = new Float32Array(totalEdges).fill(NaN);
  const routePatternId = new Int32Array(totalEdges).fill(-1);
  const srcEdgeId = new Int32Array(totalEdges).fill(-1);
  const wayId = new Float64Array(totalEdges);

  const si = parseSchemaIndices(manifest.edge_schema);
  let hasSlope = false;
  let hasVehicle = false;
  let hasMainRoad = false;
  let idx = 0;

  for (let c = 0; c < edgeChunks.length; c++) {
    const edges = (edgeChunks[c] && edgeChunks[c].edges) || [];
    const ids = (mapChunks && mapChunks[c] && mapChunks[c].ids) || [];
    for (let i = 0; i < edges.length; i++) {
      const pe = parsePackEdge(edges[i], si);
      if (pe.u < 0 || pe.u >= nNodes || pe.v < 0 || pe.v >= nNodes) continue;
      to[idx] = pe.v;
      walkS[idx] = pe.walk_s;
      trS[idx] = pe.transit_s;
      vehS[idx] = pe.vehicle_s;
      flags[idx] = pe.flags & 0xff;
      layer[idx] = pe.layer & 0xff;
      handM[idx] = pe.hand_m;
      slopePct[idx] = pe.slope_pct;
      routePatternId[idx] = pe.route_pattern_id >= 0 ? pe.route_pattern_id : -1;
      if (!Number.isNaN(pe.slope_pct)) hasSlope = true;
      if (pe.vehicle_s >= 0) hasVehicle = true;
      if ((flags[idx] & FLAG_MAIN_ROAD) !== 0) hasMainRoad = true;
      srcEdgeId[idx] = ids[i] && Number.isFinite(Number(ids[i][0])) ? Number(ids[i][0]) : -1;
      wayId[idx] = ids[i] ? Number(ids[i][1]) : 0;
      next[idx] = head[pe.u];
      head[pe.u] = idx;
      idx++;
    }
  }

  return {
    cityId,
    version: packVersionOf(manifest),
    schemaVersion: hasVehicle || hasSlope ? 'v2' : 'v1',
    hasSlope,
    hasVehicle,
    hasMainRoad,
    hasRouteMeta: Boolean(routeMeta && Object.keys(routeMeta).length > 0),
    nodes,
    facilities: facilities || [],
    edgeCount: idx,
    totalMb: manifest.total_mb,
    head,
    next,
    to,
    walkS,
    trS,
    vehS,
    flags,
    layer,
    handM,
    slopePct,
    routePatternId,
    srcEdgeId,
    wayId,
    busSegMap: busSegMap || null,
    routeMeta: routeMeta || null,
  };
}

function resolveRouteLabel(routeMeta, rpid, mode) {
  if (rpid === null || rpid === undefined || rpid < 0) return null;
  if (routeMeta) {
    const entry = routeMeta[String(rpid)];
    if (entry && typeof entry.label === 'string' && entry.label.length > 0) {
      return entry.label;
    }
  }
  if (mode === 'metro') return `Metro #${rpid}`;
  if (mode === 'bus') return `Bus #${rpid}`;
  return null;
}

function classifyEdgeLeg(graph, e, edgePath, pos) {
  const lyr = graph.layer ? graph.layer[e] : 0;
  const rawRpid = graph.routePatternId ? graph.routePatternId[e] : -1;
  const rpid = rawRpid >= 0 ? rawRpid : null;
  if (lyr === 0) return { mode: 'walk', routePatternId: null, routeLabel: null };
  if (lyr === 1) return { mode: 'vehicle', routePatternId: null, routeLabel: null };
  if (lyr === 2) return { mode: 'bus', routePatternId: rpid, routeLabel: resolveRouteLabel(graph.routeMeta, rpid, 'bus') };
  if (lyr === 3) return { mode: 'metro', routePatternId: rpid, routeLabel: resolveRouteLabel(graph.routeMeta, rpid, 'metro') };
  if (lyr === 6) return { mode: 'transfer', routePatternId: null, routeLabel: null };
  if (lyr === 4 || lyr === 5) {
    let mode = null;
    let effRpid = rpid;
    if (rpid !== null && graph.routeMeta && graph.routeMeta[String(rpid)]) {
      const m = graph.routeMeta[String(rpid)].mode;
      if (m === 'bus' || m === 'metro') mode = m;
    }
    if (!mode && Array.isArray(edgePath)) {
      const neighborPos = lyr === 4 ? pos + 1 : pos - 1;
      if (neighborPos >= 0 && neighborPos < edgePath.length) {
        const ne = edgePath[neighborPos];
        const nLyr = graph.layer ? graph.layer[ne] : 0;
        const nRpidRaw = graph.routePatternId ? graph.routePatternId[ne] : -1;
        const nRpid = nRpidRaw >= 0 ? nRpidRaw : null;
        if (nLyr === 2 || nLyr === 3) {
          mode = nLyr === 3 ? 'metro' : 'bus';
          if (effRpid === null) effRpid = nRpid;
        }
      }
    }
    if (mode === 'bus' || mode === 'metro') {
      return {
        mode,
        routePatternId: effRpid,
        routeLabel: resolveRouteLabel(graph.routeMeta, effRpid, mode),
      };
    }
    return { mode: 'transfer', routePatternId: effRpid, routeLabel: null };
  }
  return { mode: 'walk', routePatternId: null, routeLabel: null };
}

function normalizeCrowdingLevel(val) {
  if (val === 'red' || val === 'amber' || val === 'green') return val;
  return null;
}

function buildLegs(graph, edgePath, edgeWeights, nodePath, crowdingByPattern) {
  const legs = [];
  const hasNodes = Array.isArray(nodePath) && nodePath.length === edgePath.length + 1;
  for (let i = 0; i < edgePath.length; i++) {
    const e = edgePath[i];
    const w = edgeWeights[i];
    const info = classifyEdgeLeg(graph, e, edgePath, i);
    const lyr = graph.layer ? graph.layer[e] : 0;
    const isWalkLike = lyr === 0 || lyr === 6;
    const slopeUnknownInc = isWalkLike && Number.isNaN(graph.slopePct[e]) ? 1 : 0;
    const stepsInc = isWalkLike && (graph.flags[e] & FLAG_STEPS) !== 0 ? 1 : 0;
    const cr =
      crowdingByPattern && info.routePatternId !== null && info.routePatternId !== undefined
        ? normalizeCrowdingLevel(crowdingByPattern[String(info.routePatternId)])
        : null;
    const uCoord = hasNodes ? [graph.nodes.lon[nodePath[i]], graph.nodes.lat[nodePath[i]]] : null;
    const vCoord = hasNodes ? [graph.nodes.lon[nodePath[i + 1]], graph.nodes.lat[nodePath[i + 1]]] : null;

    const prev = legs.length > 0 ? legs[legs.length - 1] : null;
    if (prev && prev.mode === info.mode && prev.routePatternId === info.routePatternId) {
      prev.timeS += w;
      prev.edgeCount += 1;
      prev.slopeUnknownEdges += slopeUnknownInc;
      prev.stepsCount += stepsInc;
      if (cr && (!prev.crowding || (cr === 'red') || (cr === 'amber' && prev.crowding === 'green'))) {
        prev.crowding = cr;
      }
      if (vCoord && prev.coords) prev.coords.push(vCoord);
    } else {
      const legObj = {
        mode: info.mode,
        timeS: w,
        edgeCount: 1,
        routePatternId: info.routePatternId,
        routeLabel: info.routeLabel,
        slopeUnknownEdges: slopeUnknownInc,
        stepsCount: stepsInc,
      };
      if (cr) legObj.crowding = cr;
      if (uCoord && vCoord) legObj.coords = [uCoord, vCoord];
      legs.push(legObj);
    }
  }
  return legs;
}

function packVersionOf(manifest) {
  if (!manifest) return '';
  if (manifest.version) return String(manifest.version);
  return `${manifest.assumptions_hash || ''}:${manifest.edges_count || 0}:${manifest.total_bytes || 0}`;
}

function routeGraph(graph, opts) {
  if (!graph) throw new Error('Phone pack not loaded');
  const o = opts || {};
  const travelMode = o.travelMode === 'vehicle' ? 'vehicle' : 'walk_transit';
  const originLon = Number(o.originLon);
  const originLat = Number(o.originLat);
  const facilityType = o.facilityType || 'hospital';
  const stageM = Number(o.stageM || 0);
  const requestedProfile = typeof o.profile === 'string' ? o.profile : '';
  const profileCfg = resolveProfileConfig(
    requestedProfile,
    Boolean(o.stepFree),
    Boolean(o.wellLitSafe),
    o.maxSlopePct,
  );
  const wellLitSafe = profileCfg.wellLitSafe;
  const stepFree = profileCfg.stepFree;
  const profile = profileCfg.profile;
  const maxSlopePct = profileCfg.maxSlopePct;
  const crowdingByPattern = o.crowdingByPattern && typeof o.crowdingByPattern === 'object' ? o.crowdingByPattern : null;
  const allowVehicle = Boolean(o.allowVehicle);
  const rawLimit = o.searchLimitS !== undefined ? o.searchLimitS : o.limitS;
  const limitS = Number.isFinite(Number(rawLimit)) ? Number(rawLimit) : 7200;
  const skipCompare = Boolean(o._skipCompare);

  const start = Number.isInteger(o.startNode)
    ? o.startNode
    : nearestNodeInArrays(graph.nodes.lon, graph.nodes.lat, originLon, originLat, graph, travelMode);
  if (start < 0 || start >= graph.nodes.n) throw new Error('Could not snap origin to offline graph');

  const closedWays = new Set();
  for (const w of (o.closedWayIds || [])) {
    const n = Number(w);
    if (Number.isFinite(n) && n > 0) closedWays.add(n);
  }
  const localClosedWays = new Set();
  for (const w of (o.localClosedWayIds || [])) {
    const n = Number(w);
    if (Number.isFinite(n) && n > 0) {
      closedWays.add(n);
      localClosedWays.add(n);
    }
  }
  const overrideOpenWays = new Set();
  for (const w of (o.overrideOpenWayIds || [])) {
    const n = Number(w);
    if (Number.isFinite(n) && n > 0 && !localClosedWays.has(n)) overrideOpenWays.add(n);
  }
  const overrideOpenEdges = new Set();
  for (const eid of (o.overrideOpenEdgeIds || [])) {
    const n = Number(eid);
    if (Number.isFinite(n) && n >= 0) overrideOpenEdges.add(Math.trunc(n));
  }
  const closedEdgeIds = new Set();
  for (const eid of (o.closedEdgeIds || [])) {
    const n = Number(eid);
    if (Number.isFinite(n) && n >= 0) closedEdgeIds.add(Math.trunc(n));
  }
  const blockedPatterns = new Set();
  for (const pid of (o.blockedRoutePatternIds || [])) {
    const n = Number(String(pid).replace(/^pattern:/i, ''));
    if (Number.isFinite(n) && n >= 0) blockedPatterns.add(Math.trunc(n));
  }
  const localDarkWays = new Set();
  for (const w of (o.localDarkWayIds || [])) {
    const n = Number(w);
    if (Number.isFinite(n) && n > 0) localDarkWays.add(n);
  }
  const localCrowdedWays = new Set();
  for (const w of (o.localCrowdedWayIds || [])) {
    const n = Number(w);
    if (Number.isFinite(n) && n > 0) localCrowdedWays.add(n);
  }

  const targetByNode = new Map();
  for (const f of graph.facilities) {
    if (facilityType !== 'all' && f.type !== facilityType) continue;
    if (f.hand_m !== null && f.hand_m !== undefined && !Number.isNaN(Number(f.hand_m)) && stageM > 0 && Number(f.hand_m) <= stageM) {
      continue;
    }
    if (!targetByNode.has(f.n)) targetByNode.set(f.n, f);
  }
  if (targetByNode.size === 0) {
    return {
      found: false,
      travel_mode: travelMode,
      profile,
      timeS: null,
      nodePath: [],
      legs: [],
      slopeUnknownEdges: 0,
      stepsAvoided: 0,
      mainRoadShare: null,
      privacyNote: PRIVACY_NOTE,
      reason: 'No open facilities of this type under active published closures.',
    };
  }

  const nNodes = graph.nodes.n;
  const dist = new Float64Array(nNodes);
  dist.fill(Infinity);
  const prevNode = new Int32Array(nNodes).fill(-1);
  const prevEdge = new Int32Array(nNodes).fill(-1);
  const heap = new MinHeap();
  dist[start] = 0;
  heap.push(0, start);

  // Build effective closed way set: manual/published closures + flooded road way IDs (so BUS_RIDE cascades offline).
  const effClosedWays = new Set(closedWays);
  if (travelMode !== 'vehicle' && stageM > 0 && graph.busSegMap) {
    for (let i = 0; i < graph.edgeCount; i++) {
      const wid = graph.wayId[i];
      const srcEid = graph.srcEdgeId ? graph.srcEdgeId[i] : -1;
      if (wid <= 0 || effClosedWays.has(wid)) continue;
      if (overrideOpenWays.has(wid) || (srcEid >= 0 && overrideOpenEdges.has(srcEid))) continue;
      const fl = graph.flags[i];
      if ((fl & FLAG_UNDERPASS) !== 0 && stageM >= 0.25) effClosedWays.add(wid);
      else if ((fl & FLAG_DRY_FLYOVER) === 0 && !Number.isNaN(graph.handM[i]) && graph.handM[i] <= stageM) effClosedWays.add(wid);
    }
  }
  // Map compact edges -> closed boolean for BUS_RIDE edges whose mapped road ways intersect effClosedWays.
  const busBlocked = travelMode !== 'vehicle' && graph.busSegMap ? new Uint8Array(graph.edgeCount) : null;
  if (busBlocked && graph.busSegMap && effClosedWays.size > 0) {
    for (const [cIdxStr, wids] of Object.entries(graph.busSegMap)) {
      const ci = Number(cIdxStr);
      if (ci < 0 || ci >= graph.edgeCount) continue;
      for (let j = 0; j < wids.length; j++) {
        if (effClosedWays.has(Number(wids[j]))) { busBlocked[ci] = 1; break; }
      }
    }
  }

  let hitNode = -1;
  while (heap.size > 0) {
    const top = heap.pop();
    const d = top[0];
    const u = top[1];
    if (d > dist[u] || d > limitS) continue;
    if (targetByNode.has(u)) { hitNode = u; break; }

    for (let e = graph.head[u]; e !== -1; e = graph.next[e]) {
      const wid = graph.wayId[e];
      const srcEid = graph.srcEdgeId ? graph.srcEdgeId[e] : -1;
      if (wid > 0 && closedWays.has(wid)) continue;
      if (srcEid >= 0 && closedEdgeIds.has(srcEid)) continue;
      if (busBlocked && busBlocked[e]) continue;
      const eRpid = graph.routePatternId ? graph.routePatternId[e] : -1;
      if (eRpid >= 0 && blockedPatterns.has(eRpid)) continue;
      const isOverrideOpen =
        (wid > 0 && overrideOpenWays.has(wid)) ||
        (srcEid >= 0 && overrideOpenEdges.has(srcEid));
      const eCrowding = crowdingByPattern && eRpid >= 0 ? normalizeCrowdingLevel(crowdingByPattern[String(eRpid)]) : null;
      const w = computeEdgeWeight(graph.walkS[e], graph.trS[e], graph.flags[e], {
        travelMode,
        stageM,
        overrideOpen: isOverrideOpen,
        wellLitSafe,
        stepFree,
        maxSlopePct,
        layer: graph.layer ? graph.layer[e] : 0,
        handM: graph.handM[e],
        slopePct: graph.slopePct[e],
        vehicleS: graph.vehS[e],
        allowVehicle,
        profileCfg,
        hasMainRoad: graph.hasMainRoad,
        crowding: eCrowding,
        isLocalDark: wid > 0 && localDarkWays.has(wid),
        isLocalCrowded: wid > 0 && localCrowdedWays.has(wid),
      });
      if (w < 0) continue;

      const v = graph.to[e];
      const nd = d + w;
      if (nd < dist[v]) {
        dist[v] = nd;
        prevNode[v] = u;
        prevEdge[v] = e;
        heap.push(nd, v);
      }
    }
  }

  if (hitNode < 0) {
    return {
      found: false,
      travel_mode: travelMode,
      profile,
      timeS: null,
      nodePath: [],
      legs: [],
      slopeUnknownEdges: 0,
      stepsAvoided: 0,
      mainRoadShare: null,
      privacyNote: PRIVACY_NOTE,
      reason: 'Cut off — no open route found within 2 hours under active closures.',
    };
  }

  const nodePath = [];
  const edgePath = [];
  const coords = [];
  let cur = hitNode;
  let guard = 0;
  while (cur !== -1 && guard++ <= nNodes) {
    nodePath.push(cur);
    coords.push([graph.nodes.lon[cur], graph.nodes.lat[cur]]);
    const pe = prevEdge[cur];
    if (pe !== -1) edgePath.push(pe);
    cur = prevNode[cur];
  }
  nodePath.reverse();
  edgePath.reverse();
  coords.reverse();

  let slopeUnknownEdges = 0;
  let walkLikeEdges = 0;
  let mainRoadEdges = 0;
  let stepsOnPath = 0;
  const edgeWeights = new Array(edgePath.length);
  for (let i = 0; i < edgePath.length; i++) {
    const e = edgePath[i];
    const lyr = graph.layer ? graph.layer[e] : 0;
    const isWalkLike = lyr === 0 || lyr === 6;
    if (isWalkLike) {
      walkLikeEdges++;
      if (Number.isNaN(graph.slopePct[e])) slopeUnknownEdges++;
      if ((graph.flags[e] & FLAG_MAIN_ROAD) !== 0) mainRoadEdges++;
      if ((graph.flags[e] & FLAG_STEPS) !== 0) stepsOnPath++;
    }
    const eWid = graph.wayId[e];
    const eSrcEid = graph.srcEdgeId ? graph.srcEdgeId[e] : -1;
    const eOverrideOpen =
      (eWid > 0 && overrideOpenWays.has(eWid)) ||
      (eSrcEid >= 0 && overrideOpenEdges.has(eSrcEid));
    const eRpid = graph.routePatternId ? graph.routePatternId[e] : -1;
    const eCrowding = crowdingByPattern && eRpid >= 0 ? normalizeCrowdingLevel(crowdingByPattern[String(eRpid)]) : null;
    edgeWeights[i] = computeEdgeWeight(graph.walkS[e], graph.trS[e], graph.flags[e], {
      travelMode,
      stageM,
      overrideOpen: eOverrideOpen,
      wellLitSafe,
      stepFree,
      maxSlopePct,
      layer: lyr,
      handM: graph.handM[e],
      slopePct: graph.slopePct[e],
      vehicleS: graph.vehS[e],
      allowVehicle,
      profileCfg,
      hasMainRoad: graph.hasMainRoad,
      crowding: eCrowding,
      isLocalDark: eWid > 0 && localDarkWays.has(eWid),
      isLocalCrowded: eWid > 0 && localCrowdedWays.has(eWid),
    });
  }
  const legs = buildLegs(graph, edgePath, edgeWeights, nodePath, crowdingByPattern);
  const mainRoadShare =
    graph.hasMainRoad && walkLikeEdges > 0
      ? Math.round((mainRoadEdges / walkLikeEdges) * 10000) / 10000
      : null;

  let stepsAvoided = 0;
  if (stepFree && travelMode !== 'vehicle' && !skipCompare) {
    const fastRes = routeGraph(graph, Object.assign({}, o, {
      startNode: start,
      stepFree: false,
      wellLitSafe: false,
      profile: 'fastest',
      _skipCompare: true,
    }));
    if (fastRes && fastRes.found && typeof fastRes._stepsOnPath === 'number') {
      stepsAvoided = Math.max(0, fastRes._stepsOnPath - stepsOnPath);
    }
  }

  const timeS = dist[hitNode];
  const fac = targetByNode.get(hitNode);
  const result = {
    found: true,
    travel_mode: travelMode,
    profile,
    time_s: Math.round(timeS),
    timeS,
    facility: fac,
    path: coords,
    nodePath,
    legs,
    slopeUnknownEdges,
    stepsAvoided,
    mainRoadShare,
    privacyNote: PRIVACY_NOTE,
  };
  if (skipCompare) {
    result._stepsOnPath = stepsOnPath;
  }
  return result;
}

/* ---- Atomic CacheStorage pack download/update ---- */
async function decodeJsonResponse(resp, compressed) {
  if (!compressed) return await resp.json();
  if (typeof DecompressionStream === 'function') {
    const ds = new DecompressionStream('gzip');
    const text = await new Response(resp.body.pipeThrough(ds)).text();
    return JSON.parse(text);
  }
  throw new Error('Browser lacks native DecompressionStream(gzip)');
}

function packFilesList(manifest) {
  const list = [manifest.files.nodes.file, manifest.files.facilities.file];
  for (const ec of manifest.files.edge_chunks) list.push(ec.file);
  for (const mc of manifest.files.edge_map_chunks) list.push(mc.file);
  if (manifest.files.bus_seg_map && manifest.files.bus_seg_map.file) list.push(manifest.files.bus_seg_map.file);
  if (manifest.files.route_meta && manifest.files.route_meta.file) list.push(manifest.files.route_meta.file);
  return list;
}

function packShaList(manifest) {
  const list = [manifest.files.nodes.sha256 || '', manifest.files.facilities.sha256 || ''];
  for (const ec of manifest.files.edge_chunks) list.push(ec.sha256 || '');
  for (const mc of manifest.files.edge_map_chunks) list.push(mc.sha256 || '');
  if (manifest.files.bus_seg_map && manifest.files.bus_seg_map.file) list.push(manifest.files.bus_seg_map.sha256 || '');
  if (manifest.files.route_meta && manifest.files.route_meta.file) list.push(manifest.files.route_meta.sha256 || '');
  return list;
}

async function sha256Hex(arrayBuffer) {
  if (typeof crypto === 'undefined' || !crypto.subtle || typeof crypto.subtle.digest !== 'function') return '';
  const digest = await crypto.subtle.digest('SHA-256', arrayBuffer);
  return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, '0')).join('');
}

function encodedCityId(cityId) {
  return encodeURIComponent(String(cityId || ''));
}

function packBaseUrl(cityId) {
  return `/phone-pack/${encodedCityId(cityId)}`;
}

function safeVersionSlug(version) {
  return encodeURIComponent(String(version || 'v0')).replace(/[^a-zA-Z0-9._-]/g, '_');
}

function versionedPackCacheName(cityId, version) {
  return `${PACK_CACHE_PREFIX}${encodedCityId(cityId)}-${safeVersionSlug(version)}`;
}

function packMetaCacheName(cityId) {
  return `${PACK_META_PREFIX}${encodedCityId(cityId)}`;
}

async function readPackFromCache(cacheName, cityId) {
  if (typeof caches === 'undefined') return null;
  const has = await caches.has(cacheName);
  if (!has) return null;
  const cache = await caches.open(cacheName);
  const baseUrl = packBaseUrl(cityId);
  const manifestUrl = `${baseUrl}/manifest.json`;
  const mResp = await cache.match(manifestUrl);
  if (!mResp) return null;
  const manifest = await mResp.json();
  const gz = Boolean(manifest.compressed);
  const files = packFilesList(manifest);
  const responses = await Promise.all(files.map((f) => cache.match(`${baseUrl}/${f}`)));
  if (responses.some((r) => !r)) return null;

  const nodes = await decodeJsonResponse(responses[0].clone(), gz);
  const facilities = await decodeJsonResponse(responses[1].clone(), gz);
  const nChunks = manifest.files.edge_chunks.length;
  const edgeChunks = [];
  const mapChunks = [];
  for (let c = 0; c < nChunks; c++) {
    edgeChunks.push(await decodeJsonResponse(responses[2 + c].clone(), gz));
    mapChunks.push(await decodeJsonResponse(responses[2 + nChunks + c].clone(), gz));
  }
  let cursor = 2 + nChunks * 2;
  const hasBusMap = Boolean(manifest.files.bus_seg_map && manifest.files.bus_seg_map.file);
  const busSegMap = hasBusMap ? await decodeJsonResponse(responses[cursor++].clone(), gz) : null;
  const hasRouteMeta = Boolean(manifest.files.route_meta && manifest.files.route_meta.file);
  const routeMeta = hasRouteMeta ? await decodeJsonResponse(responses[cursor++].clone(), gz) : null;
  return {
    manifest,
    cacheName,
    graph: buildGraphFromParsed({ cityId, manifest, nodes, facilities, edgeChunks, mapChunks, busSegMap, routeMeta }),
  };
}

async function readActivePackFromCache(cityId) {
  if (typeof caches === 'undefined') return null;
  const metaName = packMetaCacheName(cityId);
  if (await caches.has(metaName)) {
    const metaCache = await caches.open(metaName);
    const pResp = await metaCache.match(ACTIVE_POINTER_URL);
    if (pResp) {
      try {
        const ptr = await pResp.json();
        if (ptr && typeof ptr.cacheName === 'string' && ptr.cacheName) {
          const hit = await readPackFromCache(ptr.cacheName, cityId);
          if (hit) return hit;
        }
      } catch (_) {
        // fall through to legacy cache check
      }
    }
  }
  // Backward-compatible fallback for previously cached unversioned pack
  const legacyEncoded = `${PACK_CACHE_PREFIX}${encodedCityId(cityId)}`;
  const legacyHit = await readPackFromCache(legacyEncoded, cityId);
  if (legacyHit) return legacyHit;
  const legacyRaw = `${PACK_CACHE_PREFIX}${cityId}`;
  if (legacyRaw !== legacyEncoded) {
    return readPackFromCache(legacyRaw, cityId);
  }
  return null;
}

async function atomicDownloadAndCommitPack(cityId, manifest) {
  const gz = Boolean(manifest.compressed);
  const files = packFilesList(manifest);
  const expectedShas = packShaList(manifest);
  const baseUrl = packBaseUrl(cityId);
  const manifestUrl = `${baseUrl}/manifest.json`;
  const encCity = encodedCityId(cityId);
  const version = packVersionOf(manifest);
  const targetCacheName = versionedPackCacheName(cityId, version);
  const stagingName = `${PACK_STAGING_PREFIX}${encCity}-${Date.now()}`;
  const useCache = typeof caches !== 'undefined';
  const staging = useCache ? await caches.open(stagingName) : null;
  let shaRequiredCount = 0;
  let shaCheckedCount = 0;

  try {
    // Download, verify SHA-256, and stage EVERY file before touching the active version pointer
    const decoded = [];
    for (let i = 0; i < files.length; i++) {
      const url = `${baseUrl}/${files[i]}`;
      const resp = await fetch(url, { cache: 'no-store' });
      if (!resp.ok) throw new Error(`HTTP ${resp.status} downloading ${files[i]}`);
      const buf = await resp.arrayBuffer();
      const expSha = expectedShas[i];
      if (expSha) {
        shaRequiredCount++;
        const gotSha = await sha256Hex(buf);
        if (gotSha) {
          if (gotSha !== expSha) {
            throw new Error(`SHA-256 mismatch for ${files[i]} (expected ${expSha.slice(0, 8)}, got ${gotSha.slice(0, 8)})`);
          }
          shaCheckedCount++;
        }
      }
      const stagedResp = new Response(buf, {
        headers: { 'Content-Type': files[i].endsWith('.gz') ? 'application/gzip' : 'application/json' },
      });
      if (staging) await staging.put(url, stagedResp.clone());
      decoded.push(await decodeJsonResponse(stagedResp, gz));
    }
    const shaVerified = shaRequiredCount === 0 || shaCheckedCount === shaRequiredCount;
    const nodes = decoded[0];
    const facilities = decoded[1];
    const nChunks = manifest.files.edge_chunks.length;
    const edgeChunks = decoded.slice(2, 2 + nChunks);
    const mapChunks = decoded.slice(2 + nChunks, 2 + nChunks * 2);
    let cursor = 2 + nChunks * 2;
    const hasBusMap = Boolean(manifest.files.bus_seg_map && manifest.files.bus_seg_map.file);
    const busSegMap = hasBusMap ? decoded[cursor++] : null;
    const hasRouteMeta = Boolean(manifest.files.route_meta && manifest.files.route_meta.file);
    const routeMeta = hasRouteMeta ? decoded[cursor++] : null;

    // Build & verify graph in memory before committing to CacheStorage
    const graph = buildGraphFromParsed({ cityId, manifest, nodes, facilities, edgeChunks, mapChunks, busSegMap, routeMeta });
    graph.shaVerified = shaVerified;

    if (useCache && staging) {
      // Write all files to a versioned cache so any in-flight failure leaves prior version untouched
      const versionCache = await caches.open(targetCacheName);
      for (const f of files) {
        const url = `${baseUrl}/${f}`;
        const stagedResp = await staging.match(url);
        if (!stagedResp) throw new Error(`Staging verification missing ${f}`);
        await versionCache.put(url, stagedResp);
      }
      await versionCache.put(
        manifestUrl,
        new Response(JSON.stringify(manifest), {
          headers: { 'Content-Type': 'application/json' },
        }),
      );
      // Verify every chunk is committed in the new versioned cache before flipping pointer
      for (const f of files) {
        const check = await versionCache.match(`${baseUrl}/${f}`);
        if (!check) throw new Error(`Versioned cache verification missing ${f}`);
      }
      // Atomically switch active-version pointer AFTER all chunks are written
      const metaCache = await caches.open(packMetaCacheName(cityId));
      await metaCache.put(
        ACTIVE_POINTER_URL,
        new Response(JSON.stringify({ version, cacheName: targetCacheName, shaVerified }), {
          headers: { 'Content-Type': 'application/json' },
        }),
      );
      // Clean up old versioned caches and legacy unversioned cache for this city
      const versionPrefix = `${PACK_CACHE_PREFIX}${encCity}-`;
      const legacyEncoded = `${PACK_CACHE_PREFIX}${encCity}`;
      const legacyRaw = `${PACK_CACHE_PREFIX}${cityId}`;
      const allKeys = await caches.keys();
      await Promise.all(
        allKeys
          .filter((k) => {
            if (k === targetCacheName || k === stagingName) return false;
            if (k === legacyEncoded || k === legacyRaw) return true;
            if (k.startsWith(versionPrefix)) return true;
            return false;
          })
          .map((k) => caches.delete(k).catch(() => {})),
      );
    }
    return {
      graph,
      shaVerified,
      warning: shaVerified
        ? undefined
        : 'SHA-256 integrity check skipped (crypto.subtle unavailable over plain HTTP).',
    };
  } finally {
    if (useCache) {
      await caches.delete(stagingName).catch(() => {});
    }
  }
}

function packSummary(graph, extra) {
  return Object.assign({
    cityId: graph.cityId,
    version: graph.version,
    schemaVersion: graph.schemaVersion,
    hasSlope: graph.hasSlope,
    hasVehicle: graph.hasVehicle,
    hasRouteMeta: Boolean(graph.hasRouteMeta),
    shaVerified: graph.shaVerified !== false,
    nodes: graph.nodes.n,
    edges: graph.edgeCount,
    facilities: graph.facilities.length,
    totalMb: graph.totalMb,
  }, extra || {});
}

async function loadPack(cityId, opts) {
  const o = opts || {};
  const checkUpdate = Boolean(o.checkUpdate);

  if (!checkUpdate && pack && pack.cityId === cityId) {
    return packSummary(pack, { source: 'memory' });
  }

  // Try committed local cache (version pointer or legacy fallback) for instant offline availability
  let cached = null;
  try {
    cached = await readActivePackFromCache(cityId);
  } catch (_) {
    cached = null;
  }

  if (!checkUpdate && cached) {
    pack = cached.graph;
    return packSummary(pack, { source: 'cache' });
  }

  // Fetch latest manifest from network to install or atomically update
  const manifestUrl = `${packBaseUrl(cityId)}/manifest.json`;
  try {
    const mResp = await fetch(manifestUrl, { cache: 'no-store' });
    if (!mResp.ok) throw new Error(`Phone pack unavailable (${mResp.status}) for ${cityId}`);
    const latestManifest = await mResp.json();
    const latestVer = packVersionOf(latestManifest);

    if (cached && cached.graph.version === latestVer) {
      pack = cached.graph;
      return packSummary(pack, { source: 'cache', upToDate: true });
    }

    const committed = await atomicDownloadAndCommitPack(cityId, latestManifest);
    pack = committed.graph;
    const summaryExtra = {
      source: 'network',
      updated: Boolean(cached),
      shaVerified: committed.shaVerified,
    };
    if (committed.warning) summaryExtra.warning = committed.warning;
    return packSummary(pack, summaryExtra);
  } catch (err) {
    // Atomic rollback guarantee: if download/update failed midway, keep old cached pack alive
    if (cached) {
      pack = cached.graph;
      return packSummary(pack, {
        source: 'cache_fallback',
        updateFailed: true,
        warning: `Update failed — kept previous pack: ${String(err && err.message ? err.message : err)}`,
      });
    }
    if (pack && pack.cityId === cityId) {
      return packSummary(pack, {
        source: 'memory_fallback',
        updateFailed: true,
        warning: `Update failed — kept previous pack: ${String(err && err.message ? err.message : err)}`,
      });
    }
    throw err;
  }
}

function routeToNearestFacility(payload) {
  return routeGraph(pack, payload);
}

/* ---- Web Worker message handler (guarded for Node require compatibility) ---- */
if (typeof self !== 'undefined' && typeof self.postMessage === 'function' && typeof window === 'undefined') {
  self.onmessage = async (ev) => {
    const { id, action, payload } = ev.data;
    try {
      if (action === 'load') {
        const info = await loadPack(payload.cityId, payload);
        self.postMessage({ id, ok: true, result: info });
      } else if (action === 'route') {
        const res = routeToNearestFacility(payload);
        self.postMessage({ id, ok: true, result: res });
      } else {
        throw new Error(`Unknown worker action: ${action}`);
      }
    } catch (err) {
      self.postMessage({ id, ok: false, error: String(err && err.message ? err.message : err) });
    }
  };
}

/* ---- Pure exports for Node parity testing (module.exports + globalThis) ---- */
const _exports = {
  FLAG_STEPS,
  FLAG_LIT,
  FLAG_UNLIT,
  FLAG_UNDERPASS,
  FLAG_RIVER_BRIDGE,
  FLAG_DRY_FLYOVER,
  FLAG_MAIN_ROAD,
  DEFAULT_MAX_SLOPE_PCT,
  PRIVACY_NOTE,
  MinHeap,
  parseSchemaIndices,
  parsePackEdge,
  computeEdgeWeight,
  nearestNodeInArrays,
  buildGraphFromParsed,
  resolveRouteLabel,
  buildLegs,
  packVersionOf,
  routeGraph,
};
if (typeof globalThis !== 'undefined') {
  globalThis.AnvexaWorkerRouter = _exports;
}
if (typeof module !== 'undefined' && module.exports) {
  module.exports = _exports;
}
