import type { AgentId } from '../domain'
import { t } from '../lib/lang'

/** What each reader scored when it was measured. Shown next to its answer. */
export const EVIDENCE: Record<AgentId, string> = {
  fibrosis: t('ไม่ได้อ่านจากภาพ การคำนวณจากผลเลือดทดสอบกับ 4,889 คนในสหรัฐฯ ได้ AUROC 0.82 ที่เกณฑ์ F3 (FIB-4 ได้ 0.63) โดยเทียบกับ FibroScan ไม่ใช่ชิ้นเนื้อ ยังไม่เคยทดสอบกับคนไทย', 'Not read from the image. The blood calculation was tested on 4,889 people in the US: AUROC 0.82 at the F3 cut-off (FIB-4: 0.63), against FibroScan, not biopsy. Never tested on Thai patients'),
  steatosis: t('งานทดลอง วัดกับผู้ป่วยเพียง 55 คนในโปแลนด์ เมื่อใช้ภาพเดียว ระดับตรง 58% และคลาดไม่เกินหนึ่งระดับ 93% (ใช้เลือกสูตรด้วย) อาจแม่นน้อยลงกับเครื่องอัลตราซาวด์อื่น', 'Experimental. Tested on only 55 patients in Poland: with one image the grade was right in 58% and within one grade in 93% (the same patients were used to choose the method). It may be less accurate on other scanners'),
  lesion: t('เตือนภาพ HCC จากเกาหลีได้ 86% และเตือน 8% ของภาพจากโปแลนด์ที่ไม่น่ามีก้อน (ทั้งสองชุดใช้เลือกโมเดลด้วย) ตัดกรอบที่อยู่นอกวงตับออก ตำแหน่งและเส้นขอบอาจคลาดเคลื่อน ห้ามใช้วัดขนาดก้อน บอกได้แค่ร้ายหรือไม่ร้าย ไม่บอกชนิดก้อน', 'Flagged 86% of Korean HCC images and 8% of Polish images that should have no lesion (both sets were also used to choose the model). Boxes outside the liver outline are removed. Position and outline can be off: do not measure lesion size with them. It says only malignant or benign, not the lesion type'),
  fluke: t('รวบรวมจากข้อมูลที่กรอก ไม่ได้อ่านจากภาพ ในการสำรวจคนไทย 16,701 คน คนที่ติดและไม่ติดพยาธิกินปลาดิบพอ ๆ กัน (81% กับ 79%)', 'Collected from the data entered, not read from the image. In a survey of 16,701 people in Thailand, infected and uninfected people ate raw fish about equally often (81% and 79%)'),
}
