'use strict'
// Plays saved recordings back in real Minecraft, for a player watching in their own client (parkour/mc_replay.py).
//
//   node replay_bot.js --playlist PLAYLIST.json [--port 25570] [--origin 0,80,0] [--pad -20,100,-20] [--viewer NAME]
//        [--camera chase|overview|follow|free] [--style grass|stone|rainbow] [--speed 1] [--pause 2] [--titles true]
//        [--overlay true] [--loop false] [--photos false]
//
// For each item of the playlist (a course and the frames of one recorded episode): move to the spawn pad, clear the
// course area, build the course with /fill (as bridge/parkour_bot.js builds it, with a choice of looks), /tp onto
// the recorded start, then move the bot along the frames with its physics off. Mineflayer sends the bot's position
// to the server every tick, so other players see an ordinary player running, sprinting and jumping. Between two
// recorded ticks the position is interpolated at other speeds than 1, which keeps slow motion smooth. Nothing here acts
// or decides: the run on screen is the recorded one. This file does not touch the live bot (bridge/parkour_bot.js).
//
// Camera: --camera chase (the default) moves an invisible armor stand behind the bot every tick, facing where it is
// heading, and the viewer spectates it; overview places the viewer beside the course; follow, the bot's own eyes.
// Overlay (--overlay): what the networks did, from the recording. At each of the learned router's decisions,
// floating labels over the platforms it could choose with the probability it gave each (bridge/router_trace.js;
// the chosen one green, with particles); on the action bar the network acting this tick and the keys it pressed;
// a boss bar with the platforms reached and how the route is chosen (the router, or the course list).

const fs = require('fs')
const path = require('path')
const mineflayer = require('mineflayer')
const { Vec3 } = require('vec3')

// Shaped platforms (course.shapes): the block state of each shape name, as /setblock writes it.
const SHAPES = Object.fromEntries(JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'configs', 'block_shapes.json'), 'utf8'))
  .shapes.map(s => [s.name, s]))
function stateString (name) {
  const s = SHAPES[name]
  const props = Object.entries(s.properties).map(([k, v]) => `${k}=${v}`).join(',')
  return `minecraft:${s.block}` + (props ? `[${props}]` : '')
}

function parseArgs (argv) {
  const a = { port: 25570, host: '127.0.0.1', origin: '0,80,0', pad: '-20,100,-20', username: 'ParkourBot', viewer: '', camera: 'chase', style: 'grass', speed: 1, pause: 2, titles: 'true', overlay: 'true', loop: 'false' }
  for (let i = 2; i < argv.length; i += 2) {
    const k = argv[i].replace(/^--/, '').replace(/-([a-z])/g, (_, c) => c.toUpperCase())
    a[k] = argv[i + 1]
  }
  a.port = Number(a.port)
  a.speed = Number(a.speed)
  a.pause = Number(a.pause)
  a.titles = a.titles === 'true'
  a.overlay = a.overlay === 'true'
  a.photos = a.photos === 'true'
  a.loop = a.loop === 'true'
  a.origin = a.origin.split(',').map(Number)
  a.pad = a.pad.split(',').map(Number)
  return a
}

const args = parseArgs(process.argv)
const playlist = JSON.parse(fs.readFileSync(args.playlist, 'utf8'))
const [OX, OY, OZ] = args.origin
const GRID = [64, 32, 64]
const TICK_MS = 50

// Block looks. The bot does not simulate here, so the look is free, except that ice, slime, shaped blocks, ladders
// and water are what the run was recorded on.
const RAINBOW = ['white_concrete', 'orange_concrete', 'magenta_concrete', 'light_blue_concrete', 'yellow_concrete',
  'lime_concrete', 'pink_concrete', 'cyan_concrete', 'purple_concrete', 'blue_concrete', 'red_concrete', 'green_concrete']
function blockFor (k, n, ice, slime) {
  if ((ice || []).includes(k)) return 'minecraft:ice'
  if ((slime || []).includes(k)) return 'minecraft:slime_block'
  if (args.style === 'stone') return 'minecraft:stone'
  if (k === 0) return 'minecraft:emerald_block' // the start
  if (k === n - 1) return 'minecraft:gold_block' // the goal
  if (args.style === 'rainbow') return 'minecraft:' + RAINBOW[(k - 1) % RAINBOW.length]
  return 'minecraft:grass_block'
}
const OBSTACLE_BLOCK = () => ({ stone: 'minecraft:stone', rainbow: 'minecraft:quartz_block', grass: 'minecraft:stone_bricks' })[args.style]

const bot = mineflayer.createBot({ host: args.host, port: args.port, username: args.username, version: '1.21.4', auth: 'offline' })
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))
let corrections = 0
let playing = false

function log (msg) { process.stdout.write(`[replay] ${msg}\n`) }

async function chatCommand (cmd) {
  bot.chat(cmd)
  await sleep(30)
}

async function waitFor (cond, ms, what) {
  const t0 = Date.now()
  while (!cond()) {
    if (Date.now() - t0 > ms) throw new Error(`timed out waiting for ${what}`)
    await sleep(50)
  }
}

function isSolid (x, y, z) {
  const b = bot.blockAt(new Vec3(x + OX, y + OY, z + OZ), false)
  return !!b && b.boundingBox === 'block'
}

// Mineflayer's yaw (radians, 0 = north, counter-clockwise) as /tp's degrees.
function toNotchianYawDeg (yaw) { return (Math.PI - yaw) * 180 / Math.PI }
const coord = v => v.toFixed(6) // always decimals: Minecraft centres whole-number /tp coordinates on the block

// Still water sources as boxes that hold them exactly (one /fill each), as bridge/parkour_bot.js builds them.
function waterBoxes (water) {
  const left = new Set(water.map(w => `${w[0]},${w[1]},${w[2]}`))
  const boxes = []
  for (const [x, y, z] of water) {
    if (!left.has(`${x},${y},${z}`)) continue
    const part = [[x, y, z]]
    left.delete(`${x},${y},${z}`)
    for (let i = 0; i < part.length; i++) {
      const [a, b, c] = part[i]
      for (const [dx, dy, dz] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
        const k = `${a + dx},${b + dy},${c + dz}`
        if (left.has(k)) { left.delete(k); part.push([a + dx, b + dy, c + dz]) }
      }
    }
    const lo = [0, 1, 2].map(i => Math.min(...part.map(p => p[i])))
    const hi = [0, 1, 2].map(i => Math.max(...part.map(p => p[i])))
    if (part.length === (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)) {
      boxes.push([lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]])
    } else {
      for (const [a, b, c] of part) boxes.push([a, a, b, b, c, c])
    }
  }
  return boxes
}

async function buildCourse (c) {
  for (let k = GRID[1] - 8; k >= 0; k -= 8) { // from the top down, so no water is left above air
    await chatCommand(`/fill ${OX} ${OY + k} ${OZ} ${OX + GRID[0] - 1} ${OY + k + 7} ${OZ + GRID[2] - 1} minecraft:air`)
  }
  const shapes = c.shapes || {}
  for (const [k, [x0, x1, z0, z1, y]] of c.platforms.entries()) {
    if (shapes[k]) continue // shaped platforms last: fences and walls connect to blocks placed before them
    await chatCommand(`/fill ${x0 + OX} ${y + OY} ${z0 + OZ} ${x1 + OX} ${y + OY} ${z1 + OZ} ${blockFor(k, c.platforms.length, c.ice, c.slime)}`)
  }
  for (const [x, y, z] of c.extra || []) await chatCommand(`/setblock ${x + OX} ${y + OY} ${z + OZ} ${OBSTACLE_BLOCK()}`)
  for (const [k, name] of Object.entries(shapes)) {
    const [x0, x1, z0, z1, y] = c.platforms[Number(k)]
    if (SHAPES[name].block.endsWith('_carpet')) { // a carpet needs something below it (structure void has no collision)
      await chatCommand(`/fill ${x0 + OX} ${y - 1 + OY} ${z0 + OZ} ${x1 + OX} ${y - 1 + OY} ${z1 + OZ} minecraft:structure_void replace minecraft:air`)
    }
    await chatCommand(`/fill ${x0 + OX} ${y + OY} ${z0 + OZ} ${x1 + OX} ${y + OY} ${z1 + OZ} ${stateString(name)}`)
  }
  for (const [x, y, z, f] of c.ladders || []) { // after their walls: a ladder needs a block behind it
    await chatCommand(`/setblock ${x + OX} ${y + OY} ${z + OZ} ${stateString('ladder_' + ['north', 'east', 'south', 'west'][f])}`)
  }
  for (const [x0, x1, y0, y1, z0, z1] of waterBoxes(c.water || [])) {
    await chatCommand(`/fill ${x0 + OX} ${y0 + OY} ${z0 + OZ} ${x1 + OX} ${y1 + OY} ${z1 + OZ} minecraft:water`)
  }
  await waitFor(() => c.platforms.every(([x0, x1, z0, z1, y]) => bot.blockAt(new Vec3(x0 + OX, y + OY, z0 + OZ), false)?.name !== 'air'),
    10000, 'course blocks')
}

// A spectator camera beside and above the course, looking at its middle: [x, y, z, yaw, pitch] in world coordinates
// and Minecraft's degrees (yaw 0 = south, +90 = west; pitch positive looks down).
function overviewCamera (c) {
  const cells = c.platforms.map(([x0, x1, z0, z1, y]) => [(x0 + x1) / 2 + 0.5, y + 1, (z0 + z1) / 2 + 0.5])
  const lo = [0, 1, 2].map(i => Math.min(...cells.map(p => p[i])))
  const hi = [0, 1, 2].map(i => Math.max(...cells.map(p => p[i])))
  const mid = [0, 1, 2].map(i => (lo[i] + hi[i]) / 2)
  const span = Math.max(hi[0] - lo[0], hi[2] - lo[2], 6)
  const s = cells[0]; const g = cells[cells.length - 1]
  let dx = g[0] - s[0]; let dz = g[2] - s[2]
  const len = Math.hypot(dx, dz) || 1
  dx /= len; dz /= len
  const side = 0.35 * span + 4 // across the course's direction, close enough to see the player
  const back = 0.1 * span // and a little behind its start
  const cam = [mid[0] - dz * side - dx * back, hi[1] + 0.2 * span + 3, mid[2] + dx * side - dz * back]
  const v = [mid[0] - cam[0], mid[1] - cam[1], mid[2] - cam[2]]
  const yaw = Math.atan2(-v[0], v[2]) * 180 / Math.PI
  const pitch = -Math.atan2(v[1], Math.hypot(v[0], v[2])) * 180 / Math.PI
  return [cam[0] + OX, cam[1] + OY, cam[2] + OZ, yaw, pitch]
}

// ---- Chase camera and overlay --------------------------------------------------------------------------------------

const CAM = 'rlcam' // the camera entity's tag
const LABEL = 'rllabel' // the option labels' tag
const cam = { pos: null, h: null }
const rectCentre = r => [(r[0] + r[1] + 1) / 2, r[4] + 1, (r[2] + r[3] + 1) / 2]
const same = (a, b) => a && b && a.every((v, i) => v === b[i])
const f2 = v => v.toFixed(2)
const fire = cmd => bot.chat(cmd) // per-tick commands: not awaited (the bot is an operator: no chat-rate limit)

// The decision in force at tick i (the last one made at or before it), or null.
function decisionAt (item, i) {
  let d = null
  for (const x of item.decisions || []) { if (x.tick <= i) d = x; else break }
  return d
}

// Where the bot is heading at tick i: the router's chosen platform, or the course list's next one.
function heading (item, i) {
  const d = decisionAt(item, i)
  if (d && d.chain.length) return rectCentre(d.chain[0])
  const ps = item.course.platforms
  return rectCentre(ps[Math.min(item.cp[Math.min(i, item.cp.length - 1)] + 1, ps.length - 1)])
}

function cameraStep (item, i, snap) {
  const f = item.frames[Math.min(i, item.frames.length - 1)]
  const t = heading(item, i)
  let hx = t[0] - f[0]; let hz = t[2] - f[2]
  const hn = Math.hypot(hx, hz)
  if (hn > 0.5) { hx /= hn; hz /= hn } else if (cam.h) { [hx, hz] = cam.h } else { hx = -Math.sin(f[3]); hz = -Math.cos(f[3]) }
  if (snap || !cam.h) cam.h = [hx, hz]
  else {
    cam.h = [cam.h[0] + 0.08 * (hx - cam.h[0]), cam.h[1] + 0.08 * (hz - cam.h[1])]
    const n = Math.hypot(cam.h[0], cam.h[1]) || 1
    cam.h = [cam.h[0] / n, cam.h[1] / n]
  }
  const want = [f[0] - 6.5 * cam.h[0], f[1] + 3.2, f[2] - 6.5 * cam.h[1]]
  cam.pos = snap || !cam.pos ? want : cam.pos.map((v, k) => v + 0.2 * (want[k] - v))
  const look = [f[0] + 2.5 * cam.h[0], f[1] + 0.6, f[2] + 2.5 * cam.h[1]]
  const v = look.map((x, k) => x - cam.pos[k])
  const yaw = Math.atan2(-v[0], v[2]) * 180 / Math.PI
  const pitch = -Math.atan2(v[1], Math.hypot(v[0], v[2])) * 180 / Math.PI
  fire(`/tp @e[tag=${CAM},limit=1] ${f2(cam.pos[0] + OX)} ${f2(cam.pos[1] + OY)} ${f2(cam.pos[2] + OZ)} ${yaw.toFixed(1)} ${pitch.toFixed(1)}`)
}

function label (r, txt, color) {
  const [x, y, z] = rectCentre(r)
  fire(`/summon text_display ${f2(x + OX)} ${f2(y + OY + 1.4)} ${f2(z + OZ)} {Tags:["${LABEL}"],billboard:"center",see_through:1b,` +
    `text:'${JSON.stringify({ text: txt, color, bold: true })}',transformation:[1.8f,0f,0f,0f,0f,1.8f,0f,0f,0f,0f,1.8f,0f,0f,0f,0f,1f]}`)
}

function sparkle (r, particle, count) {
  const [x, y, z] = rectCentre(r)
  fire(`/particle minecraft:${particle} ${f2(x + OX)} ${f2(y + OY + 0.3)} ${f2(z + OZ)} ${f2((r[1] - r[0] + 1) / 3)} 0.15 ${f2((r[3] - r[2] + 1) / 3)} 0 ${count} force`)
}

const KEYS = a => [a[0] === 2 ? 'W' : a[0] === 0 ? 'S' : '', a[1] === 0 ? 'A' : a[1] === 2 ? 'D' : '',
  a[3] === 1 ? 'Sprint' : '', a[2] === 1 ? 'Jump' : ''].filter(Boolean).join(' + ') || 'no keys'
const YAW = [-20, -6, -1.5, 0, 1.5, 6, 20]

function networkAt (item, i) {
  return item.skill && item.skill[Math.min(i, item.skill.length - 1)] === '1' ? item.skill_name : item.policy_name
}

// Called once per recorded tick i (0 = the start) while the course plays.
function overlayStep (item, i, state) {
  const ps = item.course.platforms
  const net = networkAt(item, i)
  const isSkill = net === item.skill_name && !!item.skill_name
  const color = isSkill ? 'gold' : 'aqua'
  if (net !== state.net) {
    if (state.net !== null) state.switchUntil = i + 30 // the action bar says so for 1.5 s (a title would hide the bot)
    fire(`/bossbar set rl:run color ${isSkill ? 'yellow' : 'blue'}`)
    state.net = net
  }
  const cp = item.cp[Math.min(i, item.cp.length - 1)]
  const d = item.decisions ? decisionAt(item, i) : null
  if (d && d !== state.decision) { // a new decision: label every option with the router's probability
    state.decision = d
    fire(`/kill @e[tag=${LABEL}]`)
    for (const [r, p] of d.options) {
      const chosen = d.chain.length && same(r, d.chain[0])
      label(r, `${chosen ? '\u25B6 ' : ''}${Math.round(p * 100)}%`, chosen ? 'green' : p >= 0.1 ? 'yellow' : 'gray')
    }
  }
  if (!item.decisions && cp !== state.cp && cp + 1 < ps.length) { // course list: the next platform it names
    fire(`/kill @e[tag=${LABEL}]`)
    label(ps[cp + 1], 'next', 'white')
  }
  if (cp !== state.cp || d !== state.shownDecision) {
    state.cp = cp
    state.shownDecision = d
    const route = item.decisions ? 'route: learned router network' : 'route: course list'
    const pick = d && d.chain.length ? d.options.find(o => same(o[0], d.chain[0])) : null
    const extra = pick ? ` · picked ${Math.round(pick[1] * 100)}% of ${d.options.length} option${d.options.length === 1 ? '' : 's'}` : ''
    fire(`/bossbar set rl:run name ${JSON.stringify({ text: `Platform ${cp} of ${ps.length - 1} · ${route}${extra}` })}`)
    fire(`/bossbar set rl:run value ${cp}`)
  }
  if (i % 4 === 0) { // the chosen platform glitters, the platforms planned after it faintly
    const chain = d ? d.chain : (cp + 1 < ps.length ? [ps[cp + 1]] : [])
    chain.forEach((r, k) => sparkle(r, k === 0 ? 'happy_villager' : 'end_rod', k === 0 ? 6 : 1))
  }
  if (i % 2 === 0 && i < item.actions.length) {
    const a = item.actions[i]
    const turn = YAW[a[4]] ? `   turn ${YAW[a[4]] > 0 ? '+' : ''}${YAW[a[4]]}\u00B0` : ''
    const head = i < (state.switchUntil || 0) ? `\u25B6 ${net} takes over` : net
    fire(`/title @a actionbar ${JSON.stringify([{ text: head, color, bold: true }, { text: `   ${KEYS(a)}${turn}`, color: 'white' }])}`)
  }
}

async function overlayStart (item) {
  await chatCommand(`/kill @e[tag=${LABEL}]`)
  await chatCommand('/bossbar add rl:run ""')
  await chatCommand('/bossbar set rl:run players @a')
  await chatCommand(`/bossbar set rl:run max ${Math.max(1, item.course.platforms.length - 1)}`)
  await chatCommand('/bossbar set rl:run value 0')
  await chatCommand('/bossbar set rl:run visible true')
}

async function overlayEnd () {
  await chatCommand(`/kill @e[tag=${LABEL}]`)
  await chatCommand('/bossbar set rl:run visible false')
}

async function placeCamera (c, item) {
  if (!args.viewer || args.camera === 'free') return
  if (args.camera === 'chase') {
    const f = item.frames[0]
    await chatCommand(`/kill @e[tag=${CAM}]`)
    await chatCommand(`/summon armor_stand ${f2(f[0] + OX)} ${f2(f[1] + OY + 3)} ${f2(f[2] + OZ)} {Tags:["${CAM}"],Invisible:1b,Marker:1b,NoGravity:1b,Invulnerable:1b}`)
    await sleep(100)
    cameraStep(item, 0, true)
    await sleep(100)
    await chatCommand(`/spectate @e[tag=${CAM},limit=1] ${args.viewer}`)
    return
  }
  if (args.camera === 'follow') {
    await chatCommand(`/spectate ${args.username} ${args.viewer}`)
    return
  }
  await chatCommand(`/execute as ${args.viewer} run spectate`) // stop following anything
  const [x, y, z, yaw, pitch] = overviewCamera(c)
  await chatCommand(`/tp ${args.viewer} ${x.toFixed(2)} ${y.toFixed(2)} ${z.toFixed(2)} ${yaw.toFixed(1)} ${pitch.toFixed(1)}`)
}

function text (s, color) { return JSON.stringify({ text: s, color }) }

// One frame between recorded ticks: f = [x, y, z, yaw, onGround, sprint] in course coordinates.
function show (a, b, t) {
  let dy = b[3] - a[3]
  if (dy > Math.PI) dy -= 2 * Math.PI
  if (dy < -Math.PI) dy += 2 * Math.PI
  bot.entity.position.set(OX + a[0] + (b[0] - a[0]) * t, OY + a[1] + (b[1] - a[1]) * t, OZ + a[2] + (b[2] - a[2]) * t)
  bot.entity.velocity.set(0, 0, 0)
  bot.entity.yaw = a[3] + dy * t
  bot.entity.pitch = args.camera === 'follow' ? -0.35 : 0 // from its eyes, a little down so the next platforms show
  bot.entity.onGround = !!(t < 0.5 ? a[4] : b[4])
  const sprint = !!(t < 0.5 ? a[5] : b[5])
  if (bot.getControlState('sprint') !== sprint) bot.setControlState('sprint', sprint) // sprint particles and pose
}

// Plays the frames in real time (divided by --speed); Mineflayer sends whatever position is current every tick.
// At normal speed, one recorded frame per tick of the bot's own physics loop: the 'physicsTick' handler puts the bot
// on the frame after Mineflayer's physics step and before it sends the position, so the server receives exactly
// the recorded positions, tick by tick, as in the live run (no interpolated in-between points it could correct).
function playTicks (frames, onTick) {
  return new Promise(resolve => {
    let i = 0
    const step = () => {
      const f = frames[Math.min(i, frames.length - 1)]
      show(f, f, 0)
      if (onTick) onTick(Math.min(i, frames.length - 1))
      if (++i >= frames.length) {
        bot.removeListener('physicsTick', step)
        bot.physicsEnabled = false
        resolve()
      }
    }
    bot.on('physicsTick', step)
    bot.physicsEnabled = true
  })
}

// Other speeds: frames by the wall clock, interpolated between recorded ticks (smooth slow motion).
function playFrames (frames, onTick) {
  if (args.speed === 1) return playTicks(frames, onTick)
  const tick = TICK_MS / args.speed
  const t0 = Date.now()
  let done = -1
  return new Promise(resolve => {
    const timer = setInterval(() => {
      const f = (Date.now() - t0) / tick
      const i = Math.floor(f)
      if (onTick && Math.min(i, frames.length - 1) > done) { done = Math.min(i, frames.length - 1); onTick(done) }
      if (i >= frames.length - 1) {
        const last = frames[frames.length - 1]
        show(last, last, 0)
        clearInterval(timer)
        resolve()
        return
      }
      show(frames[i], frames[i + 1], f - i)
    }, 5)
  })
}

async function playItem (item, n, total) {
  const c = item.course
  bot.physicsEnabled = true
  bot.clearControlStates()
  await chatCommand(`/tp ${args.username} ${args.pad[0]} ${args.pad[1]} ${args.pad[2]}`)
  await sleep(200)
  await buildCourse(c)
  const f0 = item.frames[0]
  await chatCommand(`/tp ${args.username} ${coord(f0[0] + OX)} ${coord(f0[1] + OY)} ${coord(f0[2] + OZ)} ${toNotchianYawDeg(f0[3]).toFixed(4)} 0`)
  await waitFor(() => bot.entity.position.distanceTo(new Vec3(f0[0] + OX, f0[1] + OY, f0[2] + OZ)) < 1e-3, 10000, 'teleport')
  bot.physicsEnabled = false
  show(f0, f0, 0)
  await placeCamera(c, item)
  if (args.overlay) await overlayStart(item)
  log(`film-start ${n - 1}`) // parkour/mc_replay.py --record starts this course's video here
  await sleep(1000) // the camera has arrived and the recorder is running before the title shows
  if (args.titles) {
    const kind = item.kind ? `${item.kind} · ` : ''
    await chatCommand('/title @a times 5 40 10')
    await chatCommand(`/title @a subtitle ${text(`${kind}${n} of ${total} · ${c.platforms.length - 1} jumps`, 'gray')}`)
    await chatCommand(`/title @a title ${text(item.label, 'white')}`)
  }
  await sleep(args.pause * 1000)
  corrections = 0
  playing = true
  const state = { net: null, cp: -1, decision: null, shownDecision: undefined }
  await playFrames(item.frames, i => {
    if (args.camera === 'chase' && args.viewer) cameraStep(item, i, false)
    if (args.overlay) overlayStep(item, i, state)
  })
  playing = false
  const seconds = (item.ticks * TICK_MS / 1000).toFixed(2)
  const done = item.result === 'success'
  const message = done ? `Reached the goal in ${seconds} s` : `Missed: reached platform ${item.platform} of ${item.platforms - 1}`
  if (args.titles) await chatCommand(`/title @a actionbar ${text(message, done ? 'green' : 'red')}`)
  log(`${item.label} (course ${item.index}): ${message}` + (corrections ? `; the server moved the bot ${corrections} times` : ''))
  await sleep(args.pause * 1000)
  log(`film-end ${n - 1}`)
  if (args.overlay) await overlayEnd()
}

// --photos: no playback; each course is built and shown from a few angles with the recorded path drawn in particles,
// and a "photo N K" line asks parkour/mc_replay.py to capture the window (the gallery page).
function photoCameras (c) {
  const cells = c.platforms.map(([x0, x1, z0, z1, y]) => [(x0 + x1) / 2 + 0.5, y + 1, (z0 + z1) / 2 + 0.5])
  const lo = [0, 1, 2].map(i => Math.min(...cells.map(p => p[i])))
  const hi = [0, 1, 2].map(i => Math.max(...cells.map(p => p[i])))
  const mid = [0, 1, 2].map(i => (lo[i] + hi[i]) / 2)
  const span = Math.max(hi[0] - lo[0], hi[2] - lo[2], 6)
  const s = cells[0]; const g = cells[cells.length - 1]
  let dx = g[0] - s[0]; let dz = g[2] - s[2]
  const len = Math.hypot(dx, dz) || 1
  dx /= len; dz /= len
  const aim = (cam, at) => {
    const v = [at[0] - cam[0], at[1] - cam[1], at[2] - cam[2]]
    return [cam[0] + OX, cam[1] + OY, cam[2] + OZ, Math.atan2(-v[0], v[2]) * 180 / Math.PI, -Math.atan2(v[1], Math.hypot(v[0], v[2])) * 180 / Math.PI]
  }
  return [
    aim([mid[0] - dz * (0.75 * span + 6), hi[1] + 0.35 * span + 4, mid[2] + dx * (0.75 * span + 6)], mid), // the side
    aim([s[0] - dx * 7, s[1] + 5, s[2] - dz * 7], [mid[0], lo[1], mid[2]]), // behind the start, along the course
    aim([mid[0] - dx * 0.25 * span, hi[1] + 0.9 * span + 8, mid[2] - dz * 0.25 * span], mid) // high above
  ]
}

function drawPath (frames) {
  for (let i = 0; i < frames.length; i += 2) {
    const f = frames[i]
    fire(`/particle minecraft:dust{color:[1.0,0.15,0.1],scale:1.6} ${f2(f[0] + OX)} ${f2(f[1] + OY + 0.2)} ${f2(f[2] + OZ)} 0 0 0 0 2 force`)
  }
}

async function photoItem (item, n) {
  const c = item.course
  bot.physicsEnabled = true
  bot.clearControlStates()
  await chatCommand(`/tp ${args.username} ${args.pad[0]} ${args.pad[1]} ${args.pad[2]}`)
  await sleep(200)
  await buildCourse(c)
  const f0 = item.frames[0]
  await chatCommand(`/tp ${args.username} ${coord(f0[0] + OX)} ${coord(f0[1] + OY)} ${coord(f0[2] + OZ)} ${toNotchianYawDeg(f0[3]).toFixed(4)} 0`)
  await waitFor(() => bot.entity.position.distanceTo(new Vec3(f0[0] + OX, f0[1] + OY, f0[2] + OZ)) < 1e-3, 10000, 'teleport')
  bot.physicsEnabled = false
  show(f0, f0, 0)
  await chatCommand(`/execute as ${args.viewer} run spectate`)
  const cams = photoCameras(c)
  for (let k = 0; k < cams.length; k++) {
    const [x, y, z, yaw, pitch] = cams[k]
    await chatCommand(`/tp ${args.viewer} ${f2(x)} ${f2(y)} ${f2(z)} ${yaw.toFixed(1)} ${pitch.toFixed(1)}`)
    await sleep(n === 1 && k === 0 ? 12000 : 800) // the client draws the chunks (the first time, the join pop-ups fade)
    drawPath(item.frames)
    await sleep(350)
    const shot = new Promise(resolve => process.stdin.once('data', resolve)) // parkour/mc_replay.py answers when saved
    log(`photo ${n - 1} ${k}`)
    await Promise.race([shot, sleep(10000)]) // a capture of a large window takes about a second
  }
  log(`photographed ${n}: ${item.label} (${item.kind})`)
}

bot._client.on('position', () => { if (playing) corrections++ }) // the server disagreed with a sent position

bot.once('spawn', async () => {
  try {
    log(`connected; ${playlist.items.length} recorded courses from ${playlist.source}`)
    await sleep(1500)
    if (args.viewer) {
      log(`waiting for ${args.viewer} to join 127.0.0.1:${args.port} with Minecraft Java 1.21.4 ...`)
      // Names are case-sensitive in commands; accept the player whatever case --viewer was typed in.
      // The player list only: a viewer still in spectator mode from an earlier run has no entity the bot can see.
      const joined = () => Object.keys(bot.players).find(n => n.toLowerCase() === args.viewer.toLowerCase())
      await waitFor(joined, 30 * 60 * 1000, 'viewer')
      args.viewer = joined()
      await chatCommand(`/gamemode spectator ${args.viewer}`)
      await sleep(3000) // a moment to settle in before the first course
    }
    if (args.photos) {
      await chatCommand('/title @a actionbar ""')
      await chatCommand(`/kill @e[tag=${CAM}]`) // a chase camera left in the world by an earlier run would show in the sky
      for (let i = 0; i < playlist.items.length; i++) await photoItem(playlist.items[i], i + 1)
    } else {
      do {
        for (let i = 0; i < playlist.items.length; i++) await playItem(playlist.items[i], i + 1, playlist.items.length)
      } while (args.loop)
    }
    log('done')
    await sleep(500)
    bot.quit()
    process.exit(0)
  } catch (err) {
    log('error: ' + (err && err.stack ? err.stack : err))
    process.exit(2)
  }
})

bot.on('kicked', reason => { log('kicked: ' + JSON.stringify(reason)); process.exit(3) })
bot.on('error', err => { log('connection error: ' + err.message) })
