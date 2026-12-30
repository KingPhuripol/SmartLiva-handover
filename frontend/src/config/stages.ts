import type { StageId } from '../domain'
import { t } from '../lib/lang'

export interface StageLabel {
  title: string
  detail: string
}

/** Physician-facing names for each pipeline stage. */
export const STAGE_LABELS: Record<StageId, StageLabel> = {
  intake: { title: t('รับภาพ', 'Receive image'), detail: t('อ่านไฟล์และวัดขนาด', 'Reads the file and its size') },
  quality: { title: t('ตรวจความละเอียด', 'Check resolution'), detail: t('ต้องไม่ต่ำกว่า 512 x 384 พิกเซล', 'At least 512 x 384 pixels') },
  organ: { title: t('ยืนยันว่าเป็นภาพตับ', 'Confirm it is a liver'), detail: t('ถ้าเป็นอวัยวะอื่นหรือไม่แน่ใจ ระบบจะหยุดที่นี่', 'Another organ, or not sure: the system stops here') },
  segmentation: { title: t('วาดขอบเขตตับ', 'Outline the liver'), detail: t('ตัวอ่านทุกตัวดูเฉพาะในขอบเขตนี้', 'Every reader looks only inside this outline') },
  agents: { title: t('ประเมินสี่เรื่อง', 'Assess four topics'), detail: t('ไขมันและรอยโรคอ่านจากภาพ พังผืดและพยาธิใบไม้ตับใช้ข้อมูลที่กรอก', 'Fat and lesions are read from the image. Fibrosis and liver fluke use the data entered') },
  report: { title: t('พร้อมให้แพทย์ตรวจ', 'Ready for the physician'), detail: '' },
}
