/** How many groups the jobs compiling hold in the air at once, one each: the build's front, never the tower. */
const FRONT = 3;

/**
 * How far a tower of groups that each show `weights` of it stands for the compiles told so far.
 * The groups landed show the share of the jobs that have settled, out of those asked or, while
 * fewer have been asked, `expected`, as many as the last load asked for. Without that count nothing
 * lands before the load has asked for every job, as the share of a few would overshoot. What has
 * landed never falls, and the tower is whole once the load has compiled. The groups of the next few
 * jobs compiling hang in the air, one a job.
 */
export function progress(weights: readonly number[], expected = 0) {
  const groups = weights.length;
  const shown = weights.reduce((sum, weight) => sum + weight, 0);
  let standing = 0;
  const unsettled = new Set<object>();
  const running = new Set<object>();
  let asks = 0;
  let settled = 0;
  let all = false;
  let done = false;
  let landed = 0;
  return {
    /** A job was asked for. */
    ask(job: object) {
      if (unsettled.has(job)) return;
      unsettled.add(job);
      asks++;
    },
    /** A job was granted its turn. */
    start(job: object) {
      if (unsettled.has(job)) running.add(job);
    },
    /** A job ended, made or failed. */
    settle(job: object) {
      if (!unsettled.delete(job)) return;
      running.delete(job);
      settled++;
    },
    /** The load has asked for every job its first frames need. */
    asked() {
      all = true;
    },
    /** Every job the first frames need has ended. */
    compiled() {
      done = true;
    },
    /** The groups standing, and the groups up to which those past them hang in the air. */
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
