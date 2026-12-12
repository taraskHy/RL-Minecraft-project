'use strict'
// The learned router's decisions in a recorded run, with the options it weighed (parkour/mc_replay.py).
//
//   node router_trace.js IN.json OUT.json
//
// IN: {"router": ROUTER_JSON, "fill": "policy", "cfg": {...planner config...}, "items": [{"course": ..., "init": ...,
//      "traj": [...]}, ...]}. For each item the router (bridge/router.js LearnedRouter, as bridge/policy.js Episode
// drives it) is fed the recorded states in order: start() with the start state, update() after every tick. The
// router only reads the states and the course's blocks, so it makes the decisions it made in the run; each item's
// "same" says whether they match the run's recorded "plans" exactly. At each decision the network's scores of the
// platforms in view become probabilities (softmax over the selectable ones):
// OUT: [{"same": bool, "decisions": [{"tick", "here": rect, "chain": [rect...], "options": [[rect, p]...]}]}]
// with rect = [x0, x1, z0, z1, y] in course coordinates. Display only.

const fs = require('fs')
const { LearnedRouter, RouterNet } = require('./router')
const { perceive, headHitter, DEFAULTS } = require('./planner')

const GRID = [64, 32, 64]
const [inPath, outPath] = process.argv.slice(2)
const job = JSON.parse(fs.readFileSync(inPath, 'utf8'))
const net = RouterNet.load(job.router)
const centre = p => [(p[0] + p[1] + 1) / 2, p[4] + 1, (p[2] + p[3] + 1) / 2]

function trace (item) {
  const c = item.course
  const solid = new Set()
  for (const [x0, x1, z0, z1, y] of c.platforms) for (let x = x0; x <= x1; x++) for (let z = z0; z <= z1; z++) solid.add(`${x},${y},${z}`)
  for (const [x, y, z] of c.extra || []) solid.add(`${x},${y},${z}`)
  const inGrid = (x, y, z) => x >= 0 && x < GRID[0] && y >= 0 && y < GRID[1] && z >= 0 && z < GRID[2] && solid.has(`${x},${y},${z}`)
  const cfg = { ...DEFAULTS, ...job.cfg }
  const router = new LearnedRouter(inGrid, centre(c.platforms[c.platforms.length - 1]), net, job.cfg, job.fill)
  // The network's first scoring in each decision is the choice from where the bot stands (depth 0).
  let first = null
  const logits = net.logits.bind(net)
  router.net = { logits: (t, ok) => logits(t, ok), argmax (t, ok) { const lg = logits(t, ok); if (!first) first = { lg, ok }; let b = -1; let v = -Infinity; for (let i = 0; i < lg.length; i++) if (ok[i] && lg[i] > v) { v = lg[i]; b = i } return b } }
  const decisions = []
  const decide = (fn, pos, tick) => {
    first = null
    if (!fn()) return
    // The platforms in view, in the router's order (LearnedRouter._replan).
    const cell = [Math.floor(pos[0]), 0, Math.floor(pos[2])]
    const ev = router.events[router.events.length - 1]
    const here = ev[1]
    const platforms = perceive(inGrid, cell[0], here[4] + 1, cell[2], cfg)
    const T = (cfg.head_hitters ? platforms.filter(p => !headHitter(p, platforms)) : platforms)
      .sort((a, b) => a.y - b.y || a.x0 - b.x0 || a.z0 - b.z0)
    let options = []
    if (first && first.lg.length === T.length) {
      const sel = first.lg.map((v, i) => first.ok[i] ? v : -Infinity)
      const m = Math.max(...sel)
      const e = sel.map(v => Number.isFinite(v) ? Math.exp(v - m) : 0)
      const z = e.reduce((a, b) => a + b, 0)
      options = T.map((p, i) => [p.rect(), e[i] / z]).filter(o => o[1] > 0)
    }
    decisions.push({ tick, here, chain: ev[2], options })
  }
  const s0 = item.init
  decide(() => router.start(s0.pos, s0), s0.pos, 0)
  item.traj.slice(0, -1).forEach((r, i) => { // the last state ends the episode before the router sees it
    const s = { pos: [r[0], r[1], r[2]], vel: [r[3], r[4], r[5]], onGround: !!r[6], jumpTicks: r[7] }
    decide(() => router.update(s.pos, s.onGround, i + 1, s), s.pos, i + 1)
  })
  const plans = item.plans || []
  const same = plans.length === router.events.length && plans.every((p, i) => JSON.stringify(p) === JSON.stringify(router.events[i]))
  return { same, decisions }
}

fs.writeFileSync(outPath, JSON.stringify(job.items.map(trace)))
