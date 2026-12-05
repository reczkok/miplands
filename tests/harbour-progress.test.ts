import { expect, it } from 'vitest';
import { progress } from '../src/app/harbour-progress.ts';

const GROUPS = 174;
const EVEN = Array<number>(GROUPS).fill(1);
const jobsOf = (count: number) => Array.from({ length: count }, () => ({}));

it('lands a group a settle with every compile in flight, holding only the front in the air', () => {
  const tower = progress(EVEN);
  const jobs = jobsOf(170);
  for (const job of jobs) tower.ask(job);
  tower.asked();
  for (const job of jobs) tower.start(job);
  expect(tower.reach()).toEqual({ landed: 0, lifted: 3 });
  let was = 0;
  for (const [n, job] of jobs.entries()) {
    tower.settle(job);
    const { landed, lifted } = tower.reach();
    expect(landed - was).toBeGreaterThanOrEqual(1);
    expect(lifted - landed).toBeLessThanOrEqual(n < 169 ? 3 : 0);
    was = landed;
  }
  expect(was).toBe(GROUPS);
});

it("measures against the last load's count, or lands nothing before every compile is asked, and never falls", () => {
  const fresh = progress(EVEN);
  const kept = progress(EVEN, 170);
  const both = (act: (tower: ReturnType<typeof progress>) => void) => [fresh, kept].map((tower) => (act(tower), tower.reach().landed));
  const jobs = jobsOf(170);
  // Twenty asked and settled before the rest are asked: the front hovers, and only the kept count lands a share
  expect(both((tower) => jobs.slice(0, 20).forEach((job) => (tower.ask(job), tower.start(job), tower.settle(job))))).toEqual([0, 20]);
  expect(both((tower) => (jobs.slice(20, 150).forEach((job) => tower.ask(job)), tower.asked()))).toEqual([23, 20]);
  // Late asks hold what stands rather than take it back
  expect(both((tower) => jobs.slice(150).forEach((job) => tower.ask(job)))).toEqual([23, 20]);
  expect(both((tower) => jobs.slice(20, 30).forEach((job) => tower.settle(job)))).toEqual([30, 30]);
  expect(both((tower) => tower.compiled())).toEqual([GROUPS, GROUPS]);
});

it('hangs a group for each compile starting, however few have been asked', () => {
  const tower = progress(EVEN);
  const [first, second] = jobsOf(2);
  tower.ask(first!);
  expect(tower.reach()).toEqual({ landed: 0, lifted: 0 });
  tower.start(first!);
  expect(tower.reach()).toEqual({ landed: 0, lifted: 1 });
  tower.ask(second!);
  tower.start(second!);
  expect(tower.reach()).toEqual({ landed: 0, lifted: 2 });
});

it('lands groups by how much of the tower they show, so a course that adds little goes up in a few settles', () => {
  // Ten wide groups, then ten that each add a sliver over them
  const tower = progress([...Array<number>(10).fill(9), ...Array<number>(10).fill(1)]);
  const jobs = jobsOf(20);
  for (const job of jobs) tower.ask(job);
  tower.asked();
  const landed = jobs.map((job) => (tower.settle(job), tower.reach().landed));
  // Each settle shows a twentieth of the tower: the wide groups take nearly two each, the slivers go up five a settle
  expect(landed).toEqual([0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 10, 15, 20]);
});
