export type Region = { x: number; y: number; w: number; h: number }
export type ReferenceSelection = { source: string | Blob; region?: Region }

export function toPng(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => canvas.toBlob(blob => {
    if (blob) resolve(blob)
    else reject(new Error('无法读取参考图片'))
  }, 'image/png'))
}

export async function cropReference(image: HTMLImageElement, area: Region): Promise<Blob> {
  const left = Math.floor(area.x * image.naturalWidth + 1e-6)
  const top = Math.floor(area.y * image.naturalHeight + 1e-6)
  const width = Math.ceil((area.x + area.w) * image.naturalWidth - 1e-6) - left
  const height = Math.ceil((area.y + area.h) * image.naturalHeight - 1e-6) - top
  if (width < 2 || height < 2 || width * height > 20_000_000) throw new Error('请选择不超过 2000 万像素的文字区域')
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d')
  if (!context) throw new Error('无法读取文字选区')
  context.drawImage(image, left, top, width, height, 0, 0, width, height)
  const blob = await toPng(canvas)
  if (blob.size > 12 * 1024 ** 2) throw new Error('文字选区超过 12 MiB，请缩小选区')
  return blob
}
