'use strict'
// Plays saved recordings back in real Minecraft, for a player watching in their own client (parkour/mc_replay.py).
//
//   node replay_bot.js --playlist PLAYLIST.json [--port 25570] [--origin 0,80,0] [--pad -20,100,-20] [--viewer NAME]
//        [--camera overview|follow|free] [--style grass|stone|rainbow] [--speed 1] [--pause 2] [--titles true]
//        [--loop false]
//
// For each item of the playlist (a course and the frames of one recorded episode): move to the spawn pad, clear the
// course area, build the course with /fill (as bridge/parkour_bot.js builds it, with a choice of looks), /tp onto
// the recorded start, then move the bot along the frames with its physics off. Mineflayer sends the bot's position
// to the server every tick, so other players see an ordinary player running, sprinting and jumping. Between two
// recorded ticks the position is interpolated, which keeps slow motion (--speed below 1) smooth. Nothing here acts
// or decides: the run on screen is the recorded one. This file does not touch the live bot (bridge/parkour_bot.js).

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
  const a = { port: 25570, host: '127.0.0.1', origin: '0,80,0', pad: '-20,100,-20', username: 'ParkourBot', viewer: '', camera: 'overview', style: 'grass', speed: 1, pause: 2, titles: 'true', loop: 'false' }
  for (let i = 2; i < argv.length; i += 2) {
    const k = argv[i].replace(/^--/, '').replace(/-([a-z])/g, (_, c) => c.toUpperCase())
    a[k] = argv[i + 1]
  }
  a.port = Number(a.port)
  a.speed = Number(a.speed)
  a.pause = Number(a.pause)
  a.titles = a.titles === 'true'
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

async function placeCamera (c) {
  if (!args.viewer || args.camera === 'free') return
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
function playFrames (frames) {
  const tick = TICK_MS / args.speed
  const t0 = Date.now()
  return new Promise(resolve => {
    const timer = setInterval(() => {
      const f = (Date.now() - t0) / tick
      const i = Math.floor(f)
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
  await placeCamera(c)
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
  await playFrames(item.frames)
  playing = false
  const seconds = (item.ticks * TICK_MS / 1000).toFixed(2)
  const done = item.result === 'success'
  const message = done ? `Reached the goal in ${seconds} s` : `Missed: reached platform ${item.platform} of ${item.platforms - 1}`
  if (args.titles) await chatCommand(`/title @a actionbar ${text(message, done ? 'green' : 'red')}`)
  log(`${item.label} (course ${item.index}): ${message}` + (corrections ? `; the server moved the bot ${corrections} times` : ''))
  await sleep(args.pause * 1000)
  log(`film-end ${n - 1}`)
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
    do {
      for (let i = 0; i < playlist.items.length; i++) await playItem(playlist.items[i], i + 1, playlist.items.length)
    } while (args.loop)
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
