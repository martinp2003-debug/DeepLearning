import type { Part3D } from '../layout3d/types'
import * as THREE from 'three'
import { HAND_FONT } from '../../viz3d/stage'
import { rng, hashSeed } from '../../viz3d/sketch'

const INK = '#1e1e1e' // text on pastel blocks, in both themes

/** Letter, head bands and matrix cells, drawn on a transparent plane just in front of a block. */
export function faceDecal(p: Part3D): THREE.Mesh | null {
  if (!p.face && !p.bands && !p.grid && !p.outlines) return null
  const res = 128 / Math.max(0.5, Math.min(p.w, p.h))
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(Math.min(1024, p.w * res))
  canvas.height = Math.round(Math.min(1024, p.h * res))
  const { width: W, height: H } = canvas
  const c = canvas.getContext('2d')
  if (!c) return null
  c.strokeStyle = INK
  if (p.grid) {
    const { rows, cols, masked, fills } = p.grid
    fills?.forEach((color, i) => {
      c.fillStyle = color
      c.fillRect(((i % cols) * W) / cols, (Math.floor(i / cols) * H) / rows, W / cols + 1, H / rows + 1)
    })
    if (masked) {
      c.fillStyle = 'rgb(30 30 30 / .5)'
      for (let i = 0; i < rows; i++) for (let j = i + 1; j < cols; j++) c.fillRect((j * W) / cols, (i * H) / rows, W / cols, H / rows)
    }
    c.globalAlpha = 0.45
    c.lineWidth = 1.5
    c.beginPath()
    for (let i = 1; i < rows; i++) c.rect(0, (i * H) / rows, W, 0)
    for (let j = 1; j < cols; j++) c.rect((j * W) / cols, 0, 0, H)
    c.stroke()
  }
  if (p.bands && p.bands > 1) {
    c.globalAlpha = 0.4
    c.lineWidth = 2
    c.setLineDash([8, 6])
    c.beginPath()
    for (let j = 1; j < p.bands; j++) {
      c.moveTo((j * W) / p.bands, 0)
      c.lineTo((j * W) / p.bands, H)
    }
    c.stroke()
  }
  if (p.outlines) {
    c.globalAlpha = 0.9
    c.lineWidth = Math.max(2, W * 0.011)
    for (const { x, y, w, h } of p.outlines) c.strokeRect(x * W, y * H, w * W, h * H)
  }
  if (p.face) {
    c.globalAlpha = 1
    c.fillStyle = INK
    c.textAlign = 'center'
    c.textBaseline = 'middle'
    const base = H * 0.72
    c.font = `${base}px ${HAND_FONT}`
    const fit = Math.min(1, (W * 0.84) / c.measureText(p.face).width)
    c.font = `${base * fit}px ${HAND_FONT}`
    c.fillText(p.face, W / 2, H * 0.54)
  }
  const map = new THREE.CanvasTexture(canvas)
  map.colorSpace = THREE.SRGBColorSpace
  map.anisotropy = 4
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(p.w, p.h), new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false }))
  mesh.position.set(p.x, p.y, p.z + p.d / 2 + 0.006)
  return mesh
}

/** Random dots on the three visible faces of a noise block. */
export function speckles(p: Part3D, seed: string): THREE.Mesh[] {
  const faces: { w: number; h: number; at: [number, number, number]; turn: [number, number, number] }[] = [
    { w: p.w, h: p.h, at: [0, 0, p.d / 2 + 0.006], turn: [0, 0, 0] },
    { w: p.d, h: p.h, at: [p.w / 2 + 0.006, 0, 0], turn: [0, Math.PI / 2, 0] },
    { w: p.w, h: p.d, at: [0, p.h / 2 + 0.006, 0], turn: [-Math.PI / 2, 0, 0] },
  ]
  const rand = rng(hashSeed(seed))
  return faces.map((f) => {
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(8, Math.round(f.w * 110))
    canvas.height = Math.max(8, Math.round(f.h * 110))
    const c = canvas.getContext('2d')
    for (let i = 0; c && i < f.w * f.h * 130; i++) {
      c.fillStyle = rand() < 0.5 ? 'rgb(30 30 30 / .75)' : 'rgb(255 255 255 / .9)'
      c.fillRect(rand() * canvas.width, rand() * canvas.height, 5, 5)
    }
    const map = new THREE.CanvasTexture(canvas)
    map.colorSpace = THREE.SRGBColorSpace
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(f.w, f.h), new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false }))
    mesh.position.set(p.x + f.at[0], p.y + f.at[1], p.z + f.at[2])
    mesh.rotation.set(...f.turn)
    return mesh
  })
}
