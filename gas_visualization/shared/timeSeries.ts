/**
 * Time-series visualization helpers shared between the renderer and tests.
 */

/**
 * Insert explicit null breaks whenever adjacent timestamps are too far apart.
 * ECharts interprets the inserted null as a line break, which prevents false
 * continuity across missing periods.
 */
export function buildBrokenLineData(timeRows, values, gapBreakSeconds) {
  const data = [];
  for (let index = 0; index < timeRows.length; index += 1) {
    const row = timeRows[index];
    const value = values[index];
    if (index > 0) {
      const previous = timeRows[index - 1];
      if ((row.timeMs - previous.timeMs) / 1000 > gapBreakSeconds) {
        data.push([previous.timeMs + 1, null]);
      }
    }
    data.push([row.timeMs, value]);
  }
  return data;
}

/** Resolve the initial visible time window after a run bundle is loaded. */
export function resolveInitialVisibleRange(timeRows, daysPerChunk) {
  if (!Array.isArray(timeRows) || timeRows.length === 0) {
    return { start: null, end: null };
  }
  const end = timeRows[timeRows.length - 1].timeMs;
  const start = timeRows[0].timeMs;
  const chunkMs = daysPerChunk * 24 * 60 * 60 * 1000;
  if (end - start <= chunkMs) {
    return { start, end };
  }
  return {
    start: end - chunkMs,
    end,
  };
}

/** Clamp one time range to the loaded dataset bounds. */
export function clampTimeRange(range, bounds) {
  const boundStart = Number(bounds?.start);
  const boundEnd = Number(bounds?.end);
  if (!Number.isFinite(boundStart) || !Number.isFinite(boundEnd)) {
    return {
      start: range?.start ?? null,
      end: range?.end ?? null,
    };
  }

  let start = Number.isFinite(Number(range?.start)) ? Number(range.start) : boundStart;
  let end = Number.isFinite(Number(range?.end)) ? Number(range.end) : boundEnd;
  if (start > end) {
    [start, end] = [end, start];
  }

  start = Math.max(boundStart, Math.min(start, boundEnd));
  end = Math.max(boundStart, Math.min(end, boundEnd));
  if (start > end) {
    start = end;
  }

  return { start, end };
}

/**
 * Resolve the rolling visible range used by the realtime monitoring page.
 * The newest point stays near the right side once enough history exists.
 */
export function resolveRealtimeVisibleRange(timeRows, currentIndex, windowSeconds, latestAnchorRatio = 0.88) {
  if (!Array.isArray(timeRows) || timeRows.length === 0 || currentIndex < 0) {
    return { start: null, end: null };
  }

  const clampedIndex = Math.min(Math.max(currentIndex, 0), timeRows.length - 1);
  const windowMs = Math.max(1, Number(windowSeconds) * 1000);
  const anchorRatio = Math.min(0.98, Math.max(0.5, Number(latestAnchorRatio) || 0.88));
  const fullStart = timeRows[0].timeMs;
  const fullEnd = timeRows[timeRows.length - 1].timeMs;
  const currentTimeMs = timeRows[clampedIndex].timeMs;
  let start = currentTimeMs - windowMs * anchorRatio;
  let end = start + windowMs;

  if (start < fullStart) {
    start = fullStart;
    end = Math.min(fullEnd, start + windowMs);
  }

  if (end > fullEnd) {
    end = fullEnd;
    start = Math.max(fullStart, end - windowMs);
  }

  return {
    start,
    end,
  };
}

/** Find the closest timestamp index using binary search on sorted rows. */
export function findNearestTimeIndex(timeRows, targetTimeMs) {
  if (!Array.isArray(timeRows) || timeRows.length === 0) {
    return -1;
  }

  let left = 0;
  let right = timeRows.length - 1;

  if (targetTimeMs <= timeRows[left].timeMs) {
    return left;
  }
  if (targetTimeMs >= timeRows[right].timeMs) {
    return right;
  }

  while (left <= right) {
    const middle = Math.floor((left + right) / 2);
    const currentTime = timeRows[middle].timeMs;

    if (currentTime === targetTimeMs) {
      return middle;
    }

    if (currentTime < targetTimeMs) {
      left = middle + 1;
    } else {
      right = middle - 1;
    }
  }

  const leftIndex = Math.min(left, timeRows.length - 1);
  const rightIndex = Math.max(right, 0);
  return Math.abs(timeRows[leftIndex].timeMs - targetTimeMs)
    < Math.abs(timeRows[rightIndex].timeMs - targetTimeMs)
    ? leftIndex
    : rightIndex;
}
