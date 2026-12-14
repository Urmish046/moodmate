import { Camera, CameraOff } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
export default function Webcam({ onCapture, onError }) {
 const video=useRef(null), stream=useRef(null), [active,setActive]=useState(false), [error,setError]=useState('')
 async function start(){try{stream.current=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'}});video.current.srcObject=stream.current;setActive(true);setError('');onError?.('')}catch{const message='Camera access is unavailable. Check browser permission or upload an image instead.';setError(message);onError?.(message)}}
 function stop(){stream.current?.getTracks().forEach(t=>t.stop());stream.current=null;setActive(false)}
 function capture(){const c=document.createElement('canvas');c.width=video.current.videoWidth;c.height=video.current.videoHeight;c.getContext('2d').drawImage(video.current,0,0);c.toBlob(b=>{if(b)onCapture(new File([b],'webcam-capture.jpg',{type:'image/jpeg'}))},'image/jpeg',.92);stop()}
 useEffect(()=>()=>stream.current?.getTracks().forEach(t=>t.stop()),[])
 return <div className="webcam"><video ref={video} autoPlay playsInline muted className={active?'visible':''}/>{active?<div className="camera-actions"><button type="button" className="button primary" onClick={capture}><Camera size={16}/> Capture</button><button type="button" className="button ghost" onClick={stop}><CameraOff size={16}/> Stop</button></div>:<button type="button" className="button ghost camera-start" onClick={start}><Camera size={16}/> Use camera</button>}{error&&<small className="error-text">{error}</small>}</div>
}
