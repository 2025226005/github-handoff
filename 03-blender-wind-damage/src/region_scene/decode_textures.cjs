// Decode only requested locally downloaded KTX2 images, using the existing Basis runtime.
const fs=require('fs'),path=require('path');
const dir=path.resolve(__dirname,'../vworld_texture_probe');
const BASIS=require(path.join(dir,'basis_transcoder.js'));
(async()=>{
 const jobs=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
 const mod=await BASIS({wasmBinary:fs.readFileSync(path.join(dir,'basis_transcoder.wasm'))});mod.initializeBasis();
 for(const job of jobs){
  const file=new mod.KTX2File(new Uint8Array(fs.readFileSync(job.input)));
  try{
   if(!file.isValid()||!file.startTranscoding())throw Error('Invalid downloaded KTX2');
   const width=file.getWidth(),height=file.getHeight();if(width*height>16777216)throw Error('Texture decode size limit');
   const bytes=new Uint8Array(file.getImageTranscodedSizeInBytes(0,0,0,13));
   if(!file.transcodeImage(bytes,0,0,0,13,0,-1,-1))throw Error('KTX2 decode failed');
   fs.writeFileSync(job.rgba,bytes);fs.writeFileSync(job.info,JSON.stringify({width,height}));
  }finally{file.close();file.delete();}
 }
 console.log(JSON.stringify({decoded_local_images:jobs.length}));
})().catch(e=>{console.error(e.message);process.exitCode=1});
