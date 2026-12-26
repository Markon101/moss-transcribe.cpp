// Offline after downloading the pinned Trelis/medical-terms-2025 Parquet.
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { createRequire } from 'node:module'
import { resolve, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { execFileSync } from 'node:child_process'
import assert from 'node:assert/strict'

const base = resolve(process.argv[2] || '.cache/asr')
const require = createRequire(join(base,'package.json'))
const { parquetReadObjects, asyncBufferFromFile } = await import(pathToFileURL(require.resolve('hyparquet')))
const digest = b => createHash('sha256').update(b).digest('hex')
const source = join(base,'medical.parquet')
assert.equal(digest(readFileSync(source)), '54b019a858d7fac62a497eb734f0fac56a5a7e93519e629eb0f9c37b2910b297')
const rows = await parquetReadObjects({ file: await asyncBufferFromFile(source), utf8:false })
const drugs = rows.filter(r=>r.category==='drug').sort((a,b)=>Number(a.difficulty_rank-b.difficulty_rank))
assert.equal(drugs.length,46)
const split = process.argv[3] || 'drugs'
assert(['drugs','replicate'].includes(split))
const out = join(base,split)
mkdirSync(out,{recursive:true})
const manifest = []
for (const r of drugs.filter((_,i)=>(i%4===0)===(split==='drugs'))) {
  const id = 'drug-'+Number(r.difficulty_rank)
  assert(r.text.toLowerCase().includes(r.term.toLowerCase()))
  const path = join(out,id+'.wav')
  execFileSync('ffmpeg',['-v','error','-y','-i','pipe:0','-ac','1','-ar','16000','-c:a','pcm_s16le',path],
    {input:r.audio.bytes})
  const seconds = Number(execFileSync('ffprobe',['-v','error','-show_entries','format=duration','-of','csv=p=0',path]))
  assert(seconds>0 && seconds<30)
  manifest.push({id,voice:r.voice,condition:'synthetic',split,seconds,
    sha256:digest(readFileSync(path)),reference:r.text,terms:[r.term]})
}
const file = join(out,'manifest.jsonl')
writeFileSync(file,manifest.map(r=>JSON.stringify(r)).join('\n')+'\n')
console.log({clips:manifest.length,manifest:digest(readFileSync(file))})
// Include the complete drug list for offline suggestion tests, never as model input.
writeFileSync(join(out,'glossary.json'),JSON.stringify(drugs.map(r=>r.term),null,2)+'\n')
