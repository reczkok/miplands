const FRONT = 3;

// A first visit has no previous compile count. Wait for the full count before landing
// any blocks, since overestimating progress would make the tower shrink
export function progress(weights: readonly number[], expected = 0) {
  const groups = weights.length;
  const shown = weights.reduce((sum, weight) => sum + weight, 0);
  let standing = 0;
  let landed = 0;

  const unsettled = new Set<object>();
  const running = new Set<object>();
  let asks = 0;
  let settled = 0;
  let all = false;
  let done = false;

  return {
    ask(job: object) {
      if (unsettled.has(job)) return;
      unsettled.add(job);
      asks++;
    },
    start(job: object) {
      if (unsettled.has(job)) running.add(job);
    },
    settle(job: object) {
      if (!unsettled.delete(job)) return;
      running.delete(job);
      settled++;
    },
    asked() {
      all = true;
    },
    compiled() {
      done = true;
    },
    reach() {
      if (done) return { landed: groups, lifted: groups };
      const known = Math.max(asks, expected, 1);
      if (all || expected) {
        const goal = (shown * settled) / known;
        while (landed < groups && standing + weights[landed]! <= goal + 1e-9) standing += weights[landed++]!;
      }
      return { landed, lifted: Math.min(groups, landed + Math.min(running.size, FRONT)) };
    },
  };
}
