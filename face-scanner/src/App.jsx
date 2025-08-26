import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as tf from '@tensorflow/tfjs'
import '@tensorflow/tfjs-backend-webgl'
import {
  createDetector,
  SupportedModels,
} from '@tensorflow-models/face-landmarks-detection'

// Single-file demo component implementing a face scanner with pose + lighting
// All processing is client-side. No data is uploaded.

const CONFIG = {
  angleThresholdDeg: 12,
  stableFramesRequired: 6,
  lighting: {
    tooDark: 60, // average luminance threshold
    tooBright: 200,
    unevenFraction: 0.18, // left/right delta fraction to flag uneven lighting
  },
}

function App() {
  const videoRef = useRef(null)
  const overlayRef = useRef(null)
  const offscreenRef = useRef(null)
  const rafRef = useRef(0)
  const detectorRef = useRef(null)
  const [isScanning, setIsScanning] = useState(false)
  const [status, setStatus] = useState('Idle')
  const [angles, setAngles] = useState({ roll: 0, yaw: 0, pitch: 0 })
  const [lighting, setLighting] = useState('')
  const stableCounterRef = useRef(0)
  const [ready, setReady] = useState(false)
  const [sourceType, setSourceType] = useState('camera') // 'camera' | 'file'
  const fileUrlRef = useRef(null)

  const solutionPath = useMemo(
    () => 'https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh',
    []
  )

  const setupBackend = useCallback(async () => {
    try {
      await tf.setBackend('webgl')
    } catch (_) {
      // Fallback silently to whatever is available
    }
    await tf.ready()
  }, [])

  const createFaceDetector = useCallback(async () => {
    const detector = await createDetector(SupportedModels.MediaPipeFaceMesh, {
      runtime: 'mediapipe',
      solutionPath,
      refineLandmarks: true,
      maxFaces: 1,
    })
    detectorRef.current = detector
  }, [solutionPath])

  const stopCamera = useCallback(() => {
    const video = videoRef.current
    if (video && video.srcObject) {
      for (const track of video.srcObject.getVideoTracks()) {
        track.stop()
      }
      video.srcObject = null
    }
  }, [])

  const unloadFileUrl = useCallback(() => {
    const video = videoRef.current
    if (video) {
      video.pause()
      video.removeAttribute('src')
      video.load()
    }
    if (fileUrlRef.current) {
      URL.revokeObjectURL(fileUrlRef.current)
      fileUrlRef.current = null
    }
  }, [])

  const destroy = useCallback(async () => {
    cancelAnimationFrame(rafRef.current)
    stopCamera()
    unloadFileUrl()
    if (detectorRef.current) {
      try { await detectorRef.current.dispose?.() } catch (_) {}
      detectorRef.current = null
    }
    setIsScanning(false)
  }, [stopCamera, unloadFileUrl])

  useEffect(() => {
    return () => { destroy() }
  }, [destroy])

  const initCamera = useCallback(async () => {
    const constraints = {
      audio: false,
      video: {
        facingMode: 'user',
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
    }
    const stream = await navigator.mediaDevices.getUserMedia(constraints)
    const video = videoRef.current
    video.srcObject = stream
    await new Promise((resolve) => {
      video.onloadedmetadata = () => resolve()
    })
    video.play()

    const width = video.videoWidth
    const height = video.videoHeight
    const overlay = overlayRef.current
    const offscreen = offscreenRef.current
    overlay.width = width
    overlay.height = height
    offscreen.width = width
    offscreen.height = height
    setReady(true)
  }, [])

  const initFromFile = useCallback(async (file) => {
    const video = videoRef.current
    stopCamera()
    unloadFileUrl()
    const url = URL.createObjectURL(file)
    fileUrlRef.current = url
    video.src = url
    await new Promise((resolve) => {
      video.onloadedmetadata = () => resolve()
    })
    await video.play()

    const width = video.videoWidth
    const height = video.videoHeight
    const overlay = overlayRef.current
    const offscreen = offscreenRef.current
    overlay.width = width
    overlay.height = height
    offscreen.width = width
    offscreen.height = height
    setReady(true)
  }, [stopCamera, unloadFileUrl])

  const drawOverlay = useCallback((keypoints, ctx) => {
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height)
    if (!keypoints || keypoints.length === 0) return
    ctx.save()
    ctx.lineWidth = 2
    ctx.strokeStyle = 'rgba(255,255,255,0.6)'
    ctx.fillStyle = 'rgba(0,0,0,0.0)'

    // Draw minimal eye-to-eye line and small nose point
    const leftEye = keypoints[33]
    const rightEye = keypoints[263]
    const nose = keypoints[1]
    if (leftEye && rightEye) {
      ctx.beginPath()
      ctx.moveTo(leftEye.x, leftEye.y)
      ctx.lineTo(rightEye.x, rightEye.y)
      ctx.stroke()
    }
    if (nose) {
      ctx.beginPath()
      ctx.arc(nose.x, nose.y, 3, 0, Math.PI * 2)
      ctx.fillStyle = 'rgba(255,255,255,0.8)'
      ctx.fill()
    }
    ctx.restore()
  }, [])

  const computeAngles = useCallback((annotations, worldLandmarks) => {
    if (!annotations || !worldLandmarks) return { roll: 0, yaw: 0, pitch: 0 }
    const leftEye = annotations[33]
    const rightEye = annotations[263]
    const nose = annotations[1]
    if (!leftEye || !rightEye || !nose) return { roll: 0, yaw: 0, pitch: 0 }

    // Roll from 2D eye line
    const rollRad = Math.atan2(
      rightEye.y - leftEye.y,
      rightEye.x - leftEye.x
    )
    const roll = (rollRad * 180) / Math.PI

    // Use world landmarks for yaw/pitch via face normal
    const L = worldLandmarks[33]
    const R = worldLandmarks[263]
    const N = worldLandmarks[1]
    if (!L || !R || !N) return { roll, yaw: 0, pitch: 0 }

    const v1 = { x: R.x - L.x, y: R.y - L.y, z: R.z - L.z }
    const v2 = { x: N.x - L.x, y: N.y - L.y, z: N.z - L.z }
    const normal = {
      x: v1.y * v2.z - v1.z * v2.y,
      y: v1.z * v2.x - v1.x * v2.z,
      z: v1.x * v2.y - v1.y * v2.x,
    }
    const len = Math.hypot(normal.x, normal.y, normal.z) || 1
    const nx = normal.x / len
    const ny = normal.y / len
    const nz = normal.z / len

    const yaw = (Math.atan2(nx, -nz) * 180) / Math.PI
    const pitch = (Math.atan2(ny, -nz) * 180) / Math.PI
    return { roll, yaw, pitch }
  }, [])

  const evaluateLighting = useCallback((ctx, keypoints) => {
    if (!keypoints || keypoints.length === 0) return 'Searching face...'
    const xs = keypoints.map(k => k.x)
    const ys = keypoints.map(k => k.y)
    const minX = Math.max(0, Math.min(...xs))
    const maxX = Math.min(ctx.canvas.width, Math.max(...xs))
    const minY = Math.max(0, Math.min(...ys))
    const maxY = Math.min(ctx.canvas.height, Math.max(...ys))
    const w = Math.max(1, Math.floor(maxX - minX))
    const h = Math.max(1, Math.floor(maxY - minY))

    const imageData = ctx.getImageData(minX, minY, w, h)
    const data = imageData.data
    let sum = 0
    let leftSum = 0
    let rightSum = 0
    const half = Math.floor(w / 2)
    let leftCount = 0
    let rightCount = 0
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4
        const r = data[idx]
        const g = data[idx + 1]
        const b = data[idx + 2]
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        sum += lum
        if (x < half) { leftSum += lum; leftCount++ } else { rightSum += lum; rightCount++ }
      }
    }
    const avg = sum / (w * h)
    const leftAvg = leftSum / Math.max(1, leftCount)
    const rightAvg = rightSum / Math.max(1, rightCount)
    const diff = Math.abs(leftAvg - rightAvg)
    const bigger = Math.max(leftAvg, rightAvg) || 1
    const frac = diff / bigger

    if (avg < CONFIG.lighting.tooDark) return 'Too dark'
    if (avg > CONFIG.lighting.tooBright) return 'Too bright'
    if (frac > CONFIG.lighting.unevenFraction) return 'Uneven lighting'
    return 'Good lighting'
  }, [])

  const maybeAutoCapture = useCallback(async (keypoints) => {
    if (!keypoints || keypoints.length === 0) return
    const nowGoodAngles =
      Math.abs(angles.roll) <= CONFIG.angleThresholdDeg &&
      Math.abs(angles.yaw) <= CONFIG.angleThresholdDeg &&
      Math.abs(angles.pitch) <= CONFIG.angleThresholdDeg
    const nowGoodLighting = lighting === 'Good lighting'
    if (nowGoodAngles && nowGoodLighting) {
      stableCounterRef.current += 1
    } else {
      stableCounterRef.current = 0
    }
    if (stableCounterRef.current >= CONFIG.stableFramesRequired) {
      stableCounterRef.current = 0
      await captureSnapshot()
      setStatus('Captured — saved')
    }
  }, [angles, lighting])

  const captureSnapshot = useCallback(async () => {
    const video = videoRef.current
    const overlay = overlayRef.current
    if (!video || !overlay) return

    const canvas = document.createElement('canvas')
    canvas.width = overlay.width
    canvas.height = overlay.height
    const ctx = canvas.getContext('2d')

    // Mirror draw of video
    ctx.save()
    ctx.scale(-1, 1)
    ctx.drawImage(video, -canvas.width, 0, canvas.width, canvas.height)
    ctx.restore()
    // Draw overlay content on top
    ctx.drawImage(overlay, 0, 0)

    const url = canvas.toDataURL('image/png')
    const a = document.createElement('a')
    a.href = url
    const ts = new Date().toISOString().replace(/[:.]/g, '-')
    a.download = `face_scan_${ts}.png`
    document.body.appendChild(a)
    a.click()
    a.remove()
  }, [])

  const loop = useCallback(async () => {
    const video = videoRef.current
    const overlay = overlayRef.current
    const offscreen = offscreenRef.current
    if (!video || !overlay || !offscreen) return

    const ctxOverlay = overlay.getContext('2d')
    const ctxOff = offscreen.getContext('2d')
    ctxOff.drawImage(video, 0, 0, offscreen.width, offscreen.height)

    try {
      const preds = await detectorRef.current?.estimateFaces(video, {
        flipHorizontal: false,
      })
      if (preds && preds.length > 0) {
        const face = preds[0]
        const kps = face.keypoints
        drawOverlay(kps, ctxOverlay)
        const ang = computeAngles(kps, face.worldLandmarks)
        setAngles(ang)
        const light = evaluateLighting(ctxOff, kps)
        setLighting(light)
        setStatus('Align your face')
        await maybeAutoCapture(kps)
      } else {
        ctxOverlay.clearRect(0, 0, overlay.width, overlay.height)
        setStatus('Searching for face…')
        setLighting('')
        stableCounterRef.current = 0
      }
    } catch (err) {
      console.error(err)
    }
    rafRef.current = requestAnimationFrame(loop)
  }, [computeAngles, drawOverlay, evaluateLighting, maybeAutoCapture])

  const start = useCallback(async () => {
    setStatus('Initializing…')
    try {
      await setupBackend()
      if (sourceType === 'camera') {
        await initCamera()
      } else {
        // If a file is selected and metadata loaded, video is already ready
        if (!ready) {
          setStatus('Select a video file first')
          return
        }
      }
      await createFaceDetector()
      setIsScanning(true)
      setStatus('Camera ready')
      rafRef.current = requestAnimationFrame(loop)
    } catch (err) {
      console.error(err)
      setStatus('Could not access camera or initialize model')
      await destroy()
    }
  }, [createFaceDetector, destroy, initCamera, loop, setupBackend, ready, sourceType])

  const stop = useCallback(async () => {
    await destroy()
    setStatus('Stopped')
  }, [destroy])

  return (
    <div className="page">
      <div className="container">
        <h1 className="title">Face Scanner</h1>
        <p className="subtitle">Photos are processed locally in your browser.</p>

        <div className="viewer">
          <video
            ref={videoRef}
            className="video"
            playsInline
            muted
            autoPlay
          />
          <canvas ref={overlayRef} className="overlay" />
          <canvas ref={offscreenRef} className="offscreen" style={{ display: 'none' }} />
        </div>

        <div className="controls">
          <input
            type="file"
            accept="video/*"
            onChange={async (e) => {
              const f = e.target.files?.[0]
              if (f) {
                setSourceType('file')
                setStatus('Video loaded')
                await initFromFile(f)
              }
            }}
          />
          <button onClick={async () => { setSourceType('camera'); setReady(false); await initCamera(); }} className="secondary">Use Camera</button>
          {!isScanning ? (
            <button onClick={start} className="primary">Start Scan</button>
          ) : (
            <button onClick={stop} className="danger">Stop</button>
          )}
          <button onClick={captureSnapshot} disabled={!ready} className="secondary">Capture Now</button>
        </div>

        <div className="status">
          <div>Roll: {angles.roll.toFixed(1)}° | Yaw: {angles.yaw.toFixed(1)}° | Pitch: {angles.pitch.toFixed(1)}°</div>
          <div>{lighting}</div>
          <div>{status}</div>
        </div>
      </div>
    </div>
  )
}

export default App
