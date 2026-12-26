// Usage from the checkout: node scripts/prepare_cv.mjs .cache/asr [pilot|names|dev|heldout]
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { createRequire } from 'node:module'
import { resolve, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { execFileSync } from 'node:child_process'
import assert from 'node:assert/strict'

const base = resolve(process.argv[2] || '.cache/asr')
const split = process.argv[3] || 'pilot'
assert(['pilot','names','dev','heldout'].includes(split))
const require = createRequire(join(base,'package.json'))
const { parquetReadObjects, asyncBufferFromFile } = await import(pathToFileURL(require.resolve('hyparquet')))
const digest = b => createHash('sha256').update(b).digest('hex')
const source = join(base,'cv.parquet')
assert.equal(digest(readFileSync(source)), '2936c6aa513b5bf663e1bf3c4db08b88f6582c7ecc95c413fcaa95a61751c47a')
const rows = await parquetReadObjects({ file: await asyncBufferFromFile(source), utf8:false })
const pilot = new Map([
  ['39812523', ['Nokia Networks','hardware','software']],
  ['19623221', ['eddy current','ultrasonic','dye penetrant','X-ray']],
  ['38504667', ['request bus','double data rate','clock input']],
  ['644390', []], ['18092106', []], ['17624767', []]
])
const id = r => r.id.replace(/^common_voice_en_/, '')
assert.equal(rows.length, 500)
assert.equal(new Set(rows.map(id)).size, rows.length)
const pilotSpeakers = new Set(rows.filter(r=>pilot.has(id(r))).map(r=>r.client_id))
assert.equal(pilotSpeakers.size, pilot.size)
const speakers = new Set(rows.map(r=>r.client_id))
assert.equal(speakers.size, 494)
const sorted = [...speakers].filter(s=>!pilotSpeakers.has(s)).sort((a,b)=>
  digest('cv25-v1/'+a).localeCompare(digest('cv25-v1/'+b),'en'))
const reserved = new Set(sorted.slice(0,100))
const group = r => pilotSpeakers.has(r.client_id) ? 'pilot' : reserved.has(r.client_id) ? 'heldout' : 'dev'
// Frozen development challenge. One literal target per positive clip.
// Empty lists are negative controls. Never select a held-out speaker.
const names = new Map([
  ['31691583',['Teresa Bleus']], ['40131446',['John Gielgud']],
  ['43372572',['Steve Lukather']], ['20046692',['Gueydan']],
  ['25093758',['perihelion']], ['20900715',['nephelometer']],
  ['20406861',['Infocom']], ['39590968',['Xeelee Sequence']],
  ['41092311',['Cedarhurst']], ['39112046',['Hewlett Packard Enterprise']],
  ['36797797',['Morera']], ['28710973',['Philip Leverhulme Equine Hospital']],
  ['18378496',[]], ['18304492',[]]
])
const selected = split==='names' ? rows.filter(r=>group(r)==='dev' && names.has(id(r))) : rows.filter(r=>group(r)===split && (split!=='pilot'||pilot.has(id(r))))
if (split==='names') {
  assert.equal(selected.length,names.size)
  assert.equal(new Set(selected.map(r=>r.client_id)).size,names.size)
  for(const r of selected) for(const term of names.get(id(r))) assert(r.transcription.includes(term))
}
const out = join(base,split)
mkdirSync(out,{recursive:true})
const manifest = []

function noisy(samples, key) {
  // Deterministic white noise at +10 dB whole-clip SNR, with common peak protection.
  let state = parseInt(digest(key).slice(0,8),16)
  const noise = Float64Array.from(samples, () => {
    state = (Math.imul(state,1664525) + 1013904223) >>> 0
    return state / 2147483648 - 1
  })
  const energy = a => a.reduce((acc,v)=>acc+v*v,0)
  const scale = Math.sqrt(energy(samples)/(10*energy(noise)))
  const mix = noise.map((v,i)=>v*scale+samples[i])
  const peak = mix.reduce((a,v)=>Math.max(a,Math.abs(v)),32767)
  return Int16Array.from(mix,v=>Math.round(v*32767/peak))
}

function emit(key, condition, pcm, r) {
  const bytes = Buffer.from(pcm.buffer,pcm.byteOffset,pcm.byteLength)
  const header = Buffer.alloc(44)
  header.write('RIFF'); header.writeUInt32LE(36+bytes.length,4)
  header.write('WAVEfmt ',8); header.writeUInt32LE(16,16)
  header.writeUInt16LE(1,20); header.writeUInt16LE(1,22)
  header.writeUInt32LE(16000,24); header.writeUInt32LE(32000,28)
  header.writeUInt16LE(2,32); header.writeUInt16LE(16,34)
  header.write('data',36); header.writeUInt32LE(bytes.length,40)
  const wav = Buffer.concat([header,bytes])
  const name = key+'-'+condition
  writeFileSync(join(out,name+'.wav'),wav)
  manifest.push({id:name, source:key, condition, split, seconds:pcm.length/16000,
    sha256:digest(wav), reference:r?.transcription ?? '', terms:(split==='names' ? names : pilot).get(key) ?? []})
}

for (const r of selected) {
  assert(r.client_id && r.up_votes>=2 && Number(r.down_votes)===0 && r.transcription.trim())
  const key = id(r)
  assert(/^\d+$/.test(key))
  const raw = execFileSync('ffmpeg',['-v','error','-i','pipe:0','-ac','1','-ar','16000','-f','s16le','pipe:1'],
    {input:r.audio.bytes,maxBuffer:2**21})
  const pcm = new Int16Array(raw.buffer,raw.byteOffset,raw.length/2)
  assert(pcm.some(v=>v!==0) && Math.abs(pcm.length/16000-r.duration)<0.2)
  emit(key,'original',pcm,r)
  if(split==='names') continue
  emit(key,'minus24dB',pcm.map(v=>Math.round(v*10**(-24/20))),r)
  emit(key,'white10dB',noisy(pcm,key),r)
}
if(split==='pilot' || split==='names') emit('control','silence',new Int16Array(48000))
const file = join(out,'manifest.jsonl')
writeFileSync(file,manifest.map(r=>JSON.stringify(r)).join('\n')+'\n')
console.log({split, sources:selected.length, clips:manifest.length, manifest:digest(readFileSync(file))})
