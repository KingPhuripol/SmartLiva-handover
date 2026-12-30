import { useEffect, useRef, useState } from 'react'
import { ScanFan } from './ScanFan'
import { UploadIcon } from './ui/Icons'
import { LOCALE, t } from '../lib/lang'
import { inboxImageUrl, listInbox, type InboxImage } from '../engine'

/** Drawn by computer. The repository holds no patient images. */
const SAMPLES = [
  { label: t('ภาพที่ 1', 'Image 1'), name: 'drawn-plain' },
  { label: t('ภาพที่ 2', 'Image 2'), name: 'drawn-lesion' },
]

interface UploadScreenProps {
  error: string | null
  hasPatientData: boolean
  onFile: (file: File) => void
  onSample: (name: string) => void
  onInbox: (image: InboxImage) => void
  onOpenPatient: () => void
}

export function UploadScreen({ error, hasPatientData, onFile, onSample, onInbox, onOpenPatient }: UploadScreenProps) {
  const input = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [inbox, setInbox] = useState<InboxImage[]>([])

  // Images arrive while this screen is open, so ask again every 5 seconds.
  useEffect(() => {
    const controller = new AbortController()
    const load = () => {
      if (!document.hidden) listInbox(controller.signal).then(setInbox, () => {})
    }
    load()
    const timer = setInterval(load, 5000)
    return () => {
      clearInterval(timer)
      controller.abort()
    }
  }, [])

  return (
    <main
      className="flex min-h-0 flex-1 flex-col overflow-x-hidden overflow-y-auto"
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false)
      }}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        const file = e.dataTransfer.files[0]
        if (file) onFile(file)
      }}
    >
      <div className="grid flex-1 items-center gap-8 px-5 pb-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-4 lg:px-8">
        <div className="relative z-10 pt-6 lg:pt-0 lg:pl-4">
          <h1 className="text-[clamp(2.3rem,4.3vw,4rem)] leading-[1.25] font-semibold tracking-[-0.01em]">
            {t('ช่วยอ่าน', 'Reading support')}
            <br />
            {t('อัลตราซาวด์ตับ', 'for liver ultrasound')}
          </h1>
          <p className="text-ink-muted mt-5 max-w-[27rem] text-[1.15rem]">
            {t('ใส่ภาพหนึ่งภาพ ระบบจะวาดขอบเขตตับ ประเมินไขมันและรอยโรค แล้วร่างรายงานให้แพทย์แก้และยืนยัน', 'Add one image. The system outlines the liver, assesses fat and lesions, and drafts a report for the physician to correct and confirm')}
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <button type="button" className="btn btn-primary" onClick={() => input.current?.click()}>
              <UploadIcon className="h-5 w-5" />
              {t('เลือกภาพ', 'Choose image')}
            </button>
            <button type="button" className="btn btn-quiet" onClick={onOpenPatient}>
              {hasPatientData ? t('แก้ข้อมูลผู้ป่วย', 'Edit patient data') : t('กรอกข้อมูลผู้ป่วย', 'Enter patient data')}
            </button>
          </div>
          <input
            ref={input}
            type="file"
            accept="image/png,image/jpeg,image/webp,image/bmp,.dcm,.dicom"
            className="sr-only"
            aria-label={t('เลือกภาพอัลตราซาวด์', 'Choose an ultrasound image')}
            tabIndex={-1}
            onChange={(e) => {
              const file = e.target.files?.[0]
              e.target.value = ''
              if (file) onFile(file)
            }}
          />
          <p className="text-ink-muted tnum mt-4 text-[0.95rem]">
            {t('หรือลากภาพมาวางตรงไหนก็ได้ รับ JPG, PNG และ DICOM ตั้งแต่ 512 x 384 พิกเซล', 'Or drop an image anywhere. JPG, PNG and DICOM, at least 512 x 384 pixels')}
          </p>
          {error && (
            <p role="alert" className="text-alert-ink mt-3 font-medium">
              {error}
            </p>
          )}
        </div>
        <div className="lg:-mt-10 lg:-mr-24">
          <ScanFan dragging={dragging} />
        </div>
      </div>

      {inbox.length > 0 && (
        <section className="border-line bg-card border-t px-5 py-5 lg:px-8">
          <div className="lg:pl-4">
            <h2 className="text-[1.1rem] font-semibold">{t('ภาพจาก PACS', 'Images from the PACS')}</h2>
            <p className="text-ink-muted text-[0.95rem]">
              {t('ล่าสุดก่อน รหัสเดียวกันคือการตรวจเดียวกัน ถ้ายังเห็นชื่อในภาพ อย่าใช้ภาพนั้น', 'Newest first. The same code means the same exam. Do not use an image that still shows a name')}
            </p>
            <ul className="mt-3 flex gap-4 overflow-x-auto pb-1">
              {inbox.map((image) => {
                const at = new Date(image.received).toLocaleTimeString(LOCALE, { hour: '2-digit', minute: '2-digit' })
                return (
                  <li key={image.id} className="shrink-0">
                    <button
                      type="button"
                      onClick={() => onInbox(image)}
                      aria-label={t(`เปิดภาพ ${image.exam} รับเมื่อ ${at}`, `Open image ${image.exam}, received at ${at}`)}
                      className="hover:outline-accent cursor-pointer overflow-hidden rounded-md bg-black outline-2 outline-transparent transition-[outline-color]"
                    >
                      <img src={inboxImageUrl(image.id)} alt="" className="h-[74px] w-[104px] object-cover" />
                    </button>
                    <p className="text-ink-muted tnum text-[0.95rem]">
                      {image.exam} · {at}
                    </p>
                  </li>
                )
              })}
            </ul>
          </div>
        </section>
      )}

      <section className="border-line bg-card border-t px-5 py-5 lg:px-8">
        <div className="flex flex-wrap items-end gap-x-8 gap-y-5 lg:pl-4">
          <div className="w-full xl:w-auto xl:self-center">
            <h2 className="text-[1.1rem] font-semibold">{t('ลองด้วยภาพตัวอย่าง', 'Try a sample image')}</h2>
            <p className="text-ink-muted text-[0.95rem]">{t('วาดด้วยคอมพิวเตอร์ ไม่ใช่ภาพผู้ป่วย', 'Drawn by computer, not from a patient')}</p>
          </div>
          {SAMPLES.map(({ label, name }) => (
            <div key={name}>
              <p className="text-ink-muted mb-1.5 text-[0.95rem]">{label}</p>
              <button
                type="button"
                onClick={() => onSample(name)}
                aria-label={`${t('ลอง', 'Try ')}${label}`}
                className="hover:outline-accent cursor-pointer overflow-hidden rounded-md bg-black outline-2 outline-transparent transition-[outline-color]"
              >
                <img src={`/scans/${name}.jpg`} alt="" className="h-[74px] w-[104px] object-cover" />
              </button>
            </div>
          ))}
          <p className="text-ink-muted max-w-[23rem] text-balance text-[0.95rem] xl:ml-auto">
            {t('ต้นแบบงานวิจัย ใช้ประกอบการอ่านของแพทย์ ไม่ใช้แทนการวินิจฉัย', "Research prototype. It supports the physician's reading and does not replace a diagnosis")}
          </p>
        </div>
      </section>
    </main>
  )
}
