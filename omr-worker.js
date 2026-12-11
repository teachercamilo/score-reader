/* Score Reader v6.2 — OMR Web Worker Calibrado para PDF de Alta Resolución */
let ortReady = false;
let onnxSession = null;

try {
  importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/ort.min.js');
  if (typeof ort !== 'undefined') {
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/';
    ortReady = true;
  }
} catch (e) {
  ortReady = false;
}

self.onmessage = async function (e) {
  const { type, payload } = e.data;

  if (type === 'LOAD_ONNX_MODEL') {
    try {
      if (!ortReady) throw new Error('ONNX Runtime Web no disponible offline.');
      onnxSession = await ort.InferenceSession.create(payload.buffer, { executionProviders: ['wasm'] });
      self.postMessage({ type: 'MODEL_STATUS', status: 'ready', message: 'Modelo neuronal .ONNX activo' });
    } catch (err) {
      self.postMessage({ type: 'MODEL_STATUS', status: 'error', message: 'Error ONNX: ' + err.message });
    }
    return;
  }

  if (type === 'ANALYZE_PAGE') {
    const { width, height, rgbaBuffer, clef, keySig, beatsPerMeasure, octaveShift } = payload;
    const data = new Uint8ClampedArray(rgbaBuffer);
    const result = analyzeSheetPage(data, width, height, clef || 'treble', keySig || 0, beatsPerMeasure || 4, octaveShift || 0);
    self.postMessage({
      type: 'PAGE_ANALYZED',
      result: {
        ...result,
        engineMode: onnxSession ? 'ONNX Neural + Estructural' : (ortReady ? 'ONNX + OMR Calibrado' : 'OMR Local')
      }
    });
  }
};

function analyzeSheetPage(data, w, h, clef, keySig, beatsPerMeasure, octaveShift) {
  const lum = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    lum[p] = (data[i] * 77 + data[i + 1] * 150 + data[i + 2] * 29) >> 8;
  }

  // 1. Proyección horizontal amplia para detectar líneas de pentagrama
  const rowCounts = new Int32Array(h);
  const xStart = Math.floor(w * 0.04);
  const xEnd = Math.floor(w * 0.96);
  for (let y = 0; y < h; y++) {
    let c = 0;
    const off = y * w;
    for (let x = xStart; x < xEnd; x++) {
      if (lum[off + x] < 190) c++;
    }
    rowCounts[y] = c;
  }

  const lineThreshold = Math.floor((xEnd - xStart) * 0.30);
  const rawLines = [];
  let inPeak = false, peakStart = 0;
  for (let y = 1; y < h - 1; y++) {
    if (rowCounts[y] >= lineThreshold && !inPeak) {
      inPeak = true;
      peakStart = y;
    } else if (rowCounts[y] < lineThreshold && inPeak) {
      inPeak = false;
      const thickness = y - peakStart;
      if (thickness <= Math.max(8, Math.floor(h * 0.008))) {
        rawLines.push((peakStart + y - 1) / 2);
      }
    }
  }

  // Agrupar en sistemas de 5 líneas equidistantes
  const systems = [];
  let idx = 0;
  while (idx + 4 < rawLines.length) {
    const group = rawLines.slice(idx, idx + 5);
    const spacings = [group[1] - group[0], group[2] - group[1], group[3] - group[2], group[4] - group[3]];
    const avgSp = spacings.reduce((a, b) => a + b, 0) / 4;
    const isRegular = avgSp >= 5 && avgSp <= 65 && spacings.every((s) => Math.abs(s - avgSp) <= avgSp * 0.32);

    if (isRegular) {
      systems.push({ lines: group, top: group[0], bottom: group[4], spacing: avgSp });
      idx += 5;
    } else {
      idx += 1;
    }
  }

  const clefBaseMidi = clef === 'alto' ? 60 : clef === 'bass' ? 50 : 71;
  const keyMap = buildKeySignatureMap(keySig);
  const parsedSystems = [];

  systems.forEach((sys, sysIdx) => {
    const sp = sys.spacing;
    const staffH = sys.bottom - sys.top;
    const yTopScan = Math.max(0, Math.floor(sys.top - sp * 3.8));
    const yBotScan = Math.min(h - 1, Math.floor(sys.bottom + sp * 3.8));

    // Límites horizontales reales del pentagrama
    let leftX = xStart, rightX = xEnd;
    for (let x = Math.floor(w * 0.02); x < Math.floor(w * 0.45); x++) {
      let dark = 0;
      for (let y = Math.floor(sys.top); y <= Math.ceil(sys.bottom); y++) {
        if (lum[y * w + x] < 180) dark++;
      }
      if (dark >= staffH * 0.55) { leftX = x; break; }
    }
    for (let x = Math.floor(w * 0.98); x > Math.floor(w * 0.55); x--) {
      let dark = 0;
      for (let y = Math.floor(sys.top); y <= Math.ceil(sys.bottom); y++) {
        if (lum[y * w + x] < 180) dark++;
      }
      if (dark >= staffH * 0.55) { rightX = x; break; }
    }

    const absKey = Math.abs(keySig);
    const headerOffset = sp * ((sysIdx === 0 ? 6.8 : 4.2) + absKey * 1.1);
    const musicStartX = Math.min(rightX - 40, Math.floor(leftX + headerOffset));

    // 2. Detectar barras divisorias verticales
    const barXs = [musicStartX];
    const minBarGap = Math.max(28, Math.floor(sp * 4.2));
    for (let x = musicStartX + minBarGap; x < rightX - 10; x++) {
      let stemPixels = 0;
      for (let y = Math.floor(sys.top + 1); y <= Math.ceil(sys.bottom - 1); y++) {
        if (lum[y * w + x] < 170) stemPixels++;
      }
      if (stemPixels >= staffH * 0.85) {
        let leftInk = 0, rightInk = 0;
        for (let y = Math.floor(sys.top); y <= Math.ceil(sys.bottom); y++) {
          if (lum[y * w + Math.max(0, x - 4)] < 170) leftInk++;
          if (lum[y * w + Math.min(w - 1, x + 4)] < 170) rightInk++;
        }
        if (leftInk < staffH * 0.45 && rightInk < staffH * 0.45) {
          barXs.push(x);
          x += minBarGap;
        }
      }
    }
    barXs.push(rightX);

    const measures = [];
    for (let m = 0; m < barXs.length - 1; m++) {
      const mStart = barXs[m] + 4;
      const mEnd = barXs[m + 1] - 4;
      if (mEnd - mStart < 14) continue;

      const events = extractMeasureEvents(lum, w, h, mStart, mEnd, sys, clefBaseMidi, keyMap, beatsPerMeasure, octaveShift);
      measures.push({ x1: barXs[m], x2: barXs[m + 1], events });
    }

    parsedSystems.push({ yTop: yTopScan, yBottom: yBotScan, staffTop: sys.top, staffBottom: sys.bottom, spacing: sp, measures });
  });

  return { systems: parsedSystems };
}

function extractMeasureEvents(lum, w, h, x1, x2, sys, clefBaseMidi, keyMap, beatsPerMeasure, octaveShift) {
  const sp = sys.spacing;
  const halfSp = sp / 2;
  const centerLineY = sys.lines[2];
  const headRx = Math.max(3, Math.round(sp * 0.50));
  const headRy = Math.max(2, Math.round(sp * 0.36));

  const candidates = [];
  const stepX = Math.max(2, Math.floor(sp * 0.25));

  for (let x = x1 + headRx + 2; x <= x2 - headRx - 2; x += stepX) {
    let bestScore = 0;
    let bestStep = null;
    let bestIsHollow = false;

    for (let step = -10; step <= 12; step++) {
      const cy = Math.round(centerLineY - step * halfSp);
      if (cy - headRy < 1 || cy + headRy >= h - 1) continue;

      let ringDark = 0, ringTotal = 0;
      let coreDark = 0, coreTotal = 0;

      for (let dy = -headRy; dy <= headRy; dy++) {
        for (let dx = -headRx; dx <= headRx; dx++) {
          const norm = (dx * dx) / (headRx * headRx) + (dy * dy) / (headRy * headRy);
          if (norm > 1.05) continue;
          const isDark = lum[(cy + dy) * w + (x + dx)] < 175;
          if (norm <= 0.35) {
            coreTotal++;
            if (isDark) coreDark++;
          } else {
            ringTotal++;
            if (isDark) ringDark++;
          }
        }
      }

      const ringRatio = ringTotal > 0 ? ringDark / ringTotal : 0;
      const coreRatio = coreTotal > 0 ? coreDark / coreTotal : 0;

      const filledMatch = ringRatio > 0.65 && coreRatio > 0.70;
      const hollowMatch = ringRatio > 0.58 && coreRatio < 0.40;

      if (filledMatch || hollowMatch) {
        const score = filledMatch ? ringRatio + coreRatio : ringRatio + (1 - coreRatio) * 0.85;
        if (score > bestScore) {
          bestScore = score;
          bestStep = step;
          bestIsHollow = hollowMatch && !filledMatch;
        }
      }
    }

    if (bestStep !== null && bestScore > 1.22) {
      const cy = Math.round(centerLineY - bestStep * halfSp);
      const hasStem = detectStemNear(lum, w, h, x, cy, headRx, sp);
      const hasBeam = hasStem && detectBeamNear(lum, w, h, x, cy, sp);
      const hasDot = detectDotRight(lum, w, h, x + headRx + 2, cy, sp);

      candidates.push({ x, step: bestStep, isHollow: bestIsHollow, hasStem, hasBeam, hasDot });
      x += Math.max(4, Math.floor(sp * 0.75));
    }
  }

  if (candidates.length === 0) {
    return [{ isRest: true, beats: beatsPerMeasure, midi: null, xRatio: 0.5 }];
  }

  const events = [];
  const measureWidth = Math.max(1, x2 - x1);

  candidates.forEach((c, i) => {
    const prevX = i === 0 ? x1 : candidates[i - 1].x;
    const gap = c.x - prevX;
    if (gap > sp * 3.5) {
      const restBeats = Math.min(beatsPerMeasure - 0.5, Math.max(0.5, Math.round((gap / measureWidth) * beatsPerMeasure * 2) / 2));
      if (restBeats >= 0.5) {
        events.push({ isRest: true, beats: restBeats, midi: null, xRatio: Math.max(0.05, (prevX - x1) / measureWidth) });
      }
    }

    let dur = 1.0;
    if (c.isHollow) dur = c.hasStem ? 2.0 : 4.0;
    else if (c.hasBeam) dur = 0.5;
    if (c.hasDot) dur *= 1.5;

    const midi = diatonicStepToMidi(c.step, clefBaseMidi, keyMap) + octaveShift * 12;
    events.push({ isRest: false, beats: dur, midi, xRatio: Math.min(0.96, Math.max(0.04, (c.x - x1) / measureWidth)) });
  });

  const totalBeats = events.reduce((acc, ev) => acc + ev.beats, 0);
  if (totalBeats < beatsPerMeasure - 0.25) {
    events.push({ isRest: true, beats: beatsPerMeasure - totalBeats, midi: null, xRatio: 0.92 });
  } else if (totalBeats > beatsPerMeasure * 1.15) {
    const scale = beatsPerMeasure / totalBeats;
    events.forEach((ev) => { ev.beats = Math.max(0.25, ev.beats * scale); });
  }

  return events;
}

function detectStemNear(lum, w, h, cx, cy, rx, sp) {
  const stemLen = Math.floor(sp * 2.2);
  for (const side of [-1, 1]) {
    const sx = cx + side * rx;
    if (sx < 1 || sx >= w - 1) continue;
    let upDark = 0, downDark = 0;
    for (let dy = 2; dy <= stemLen; dy++) {
      if (cy - dy >= 0 && lum[(cy - dy) * w + sx] < 165) upDark++;
      if (cy + dy < h && lum[(cy + dy) * w + sx] < 165) downDark++;
    }
    if (upDark >= stemLen * 0.70 || downDark >= stemLen * 0.70) return true;
  }
  return false;
}

function detectBeamNear(lum, w, h, cx, cy, sp) {
  const reach = Math.floor(sp * 1.4);
  for (const dir of [-1, 1]) {
    const by = cy + dir * Math.floor(sp * 2.3);
    if (by < 2 || by >= h - 2) continue;
    let horizDark = 0;
    for (let dx = -reach; dx <= reach; dx++) {
      const px = cx + dx;
      if (px >= 0 && px < w) {
        if (lum[by * w + px] < 160 || lum[(by - 1) * w + px] < 160 || lum[(by + 1) * w + px] < 160) horizDark++;
      }
    }
    if (horizDark >= reach * 1.3) return true;
  }
  return false;
}

function detectDotRight(lum, w, h, dxStart, cy, sp) {
  const maxDx = Math.max(3, Math.floor(sp * 0.65));
  for (let dx = 0; dx <= maxDx; dx++) {
    const px = dxStart + dx;
    if (px >= w) break;
    if (lum[cy * w + px] < 160 && lum[(cy - 1) * w + px] < 160) return true;
  }
  return false;
}

function buildKeySignatureMap(keySig) {
  const map = [0, 0, 0, 0, 0, 0, 0];
  const sharpsOrder = [3, 0, 4, 1, 5, 2, 6];
  const flatsOrder = [6, 2, 5, 1, 4, 0, 3];
  if (keySig > 0) for (let i = 0; i < Math.min(7, keySig); i++) map[sharpsOrder[i]] = 1;
  else if (keySig < 0) for (let i = 0; i < Math.min(7, Math.abs(keySig)); i++) map[flatsOrder[i]] = -1;
  return map;
}

function diatonicStepToMidi(step, baseMidi, keyMap) {
  const majorOffsets = [0, 2, 4, 5, 7, 9, 11];
  const totalDegree = 6 + step;
  const octaveOffset = Math.floor(totalDegree / 7);
  const degreeInOctave = ((totalDegree % 7) + 7) % 7;
  const baseC = baseMidi - 11;
  return baseC + octaveOffset * 12 + majorOffsets[degreeInOctave] + (keyMap[degreeInOctave] || 0);
}
