import { useState } from 'react'
import type { ClinicalData, LabData, PatientHistory } from '../domain'
import { fib4 } from '../lib/fib4'
import { Dialog } from './ui/Dialog'
import { t } from '../lib/lang'

const RISKS: Array<[keyof PatientHistory, string]> = [
  ['raw_fish_consumption', t('กินปลาน้ำจืดดิบ', 'Eats raw freshwater fish')],
  ['fluke_infection_history', t('เคยติดพยาธิใบไม้ตับ', 'Past liver fluke infection')],
  ['family_cancer_history', t('ครอบครัวมีมะเร็งท่อน้ำดี', 'Family history of bile duct cancer')],
  ['endemic_area', t('อยู่ในพื้นที่ระบาด', 'Lives in an endemic area')],
  ['hbv_positive', t('ไวรัสตับอักเสบบี', 'Hepatitis B')],
  ['hcv_positive', t('ไวรัสตับอักเสบซี (ยังมีเชื้อ)', 'Hepatitis C (current infection)')],
  ['alcohol_history', t('ดื่มแอลกอฮอล์ประจำ', 'Regular alcohol use')],
  ['diabetes', t('เบาหวาน', 'Diabetes')],
]
const SIGNS: Array<[keyof PatientHistory, string]> = [
  ['sign_periductal', t('ผนังท่อน้ำดีหนาและ echo สูง', 'Bright, thick bile duct walls')],
  ['sign_dilated_ducts', t('ท่อน้ำดีในตับโป่ง', 'Dilated ducts in the liver')],
  ['sign_mass', t('ก้อนที่สงสัยมะเร็งท่อน้ำดี', 'Mass suspicious for bile duct cancer')],
]
const BODY: Array<['weight_kg' | 'height_cm', string, number, number]> = [
  ['weight_kg', t('น้ำหนัก (กก.)', 'Weight (kg)'), 20, 300],
  ['height_cm', t('ส่วนสูง (ซม.)', 'Height (cm)'), 100, 230],
]
const LABS: Array<[keyof LabData, string, string]> = [
  ['ast', 'AST', 'U/L'],
  ['alt', 'ALT', 'U/L'],
  ['platelets', 'Platelets', '10^9/L'],
  ['alp', 'ALP', 'U/L'],
  ['ggt', 'GGT', 'U/L'],
  ['albumin', 'Albumin', 'g/dL'],
  ['ca19_9', 'CA 19-9', 'U/mL'],
]

interface PatientDialogProps {
  initial: ClinicalData | null
  onSave: (data: ClinicalData | null) => void
  onClose: () => void
}

export function PatientDialog({ initial, onSave, onClose }: PatientDialogProps) {
  const [history, setHistory] = useState<PatientHistory>(initial?.history ?? {})
  const [lab, setLab] = useState<LabData>(initial?.lab ?? {})
  const [kpa, setKpa] = useState(initial?.te?.stiffness_kpa)
  const score = fib4(history.age, lab.ast, lab.alt, lab.platelets)
  const num = (text: string) => (text === '' ? undefined : Number(text))

  return (
    <Dialog title={t('ข้อมูลผู้ป่วย', 'Patient data')} onClose={onClose}>
      <form
        className="px-6 pt-5 pb-6"
        onSubmit={(e) => {
          e.preventDefault()
          onSave({ history, lab, te: { stiffness_kpa: kpa } })
        }}
      >
        <p className="text-ink-muted">{t('ใช้ประเมินพังผืดและความเสี่ยงพยาธิใบไม้ตับ ไม่ต้องกรอกชื่อหรือเลขประจำตัวผู้ป่วย', "Used for fibrosis and liver fluke risk. Do not enter the patient's name or ID number")}</p>
        <div className="mt-5 grid grid-cols-2 gap-4 sm:grid-cols-3">
          <label>
            {t('อายุ (ปี)', 'Age (years)')}
            <input
              type="number"
              min={1}
              max={120}
              className="field tnum mt-1"
              value={history.age ?? ''}
              onChange={(e) => setHistory({ ...history, age: num(e.target.value) })}
            />
          </label>
          <label>
            {t('เพศ', 'Sex')}
            <select
              className="field mt-1"
              value={history.gender ?? ''}
              onChange={(e) => setHistory({ ...history, gender: (e.target.value || undefined) as PatientHistory['gender'] })}
            >
              <option value="">{t('ไม่ระบุ', 'Not given')}</option>
              <option value="F">{t('หญิง', 'Female')}</option>
              <option value="M">{t('ชาย', 'Male')}</option>
            </select>
          </label>
          {BODY.map(([key, label, min, max]) => (
            <label key={key}>
              {label}
              <input
                type="number"
                min={min}
                max={max}
                step="any"
                className="field tnum mt-1"
                value={history[key] ?? ''}
                onChange={(e) => setHistory({ ...history, [key]: num(e.target.value) })}
              />
            </label>
          ))}
          <label>
            FibroScan <span className="text-ink-muted text-[0.9rem]">(kPa)</span>
            <input
              type="number"
              min={1}
              max={75}
              step="any"
              className="field tnum mt-1"
              value={kpa ?? ''}
              onChange={(e) => setKpa(num(e.target.value))}
            />
          </label>
        </div>
        <p className="text-ink-muted mt-2 text-[0.95rem]">
          {t('พังผืด: ถ้ามีค่า FibroScan กรอกค่านี้อย่างเดียวได้ ถ้าไม่มี ให้กรอกอายุ เพศ น้ำหนัก ส่วนสูง AST ALT และ Platelets', 'Fibrosis: a FibroScan value is enough. Without one, enter age, sex, weight, height, AST, ALT and platelets')}
        </p>

        {([[t('ประวัติ', 'History'), RISKS], [t('สิ่งที่แพทย์เห็นในภาพ', 'What the physician saw on the scan'), SIGNS]] as const).map(([title, rows]) => (
          <fieldset key={title} className="mt-6">
            <legend className="text-[1.1rem] font-semibold">{title}</legend>
            <div className="mt-1 grid sm:grid-cols-2">
              {rows.map(([key, label]) => (
                <label key={key} className="flex min-h-11 cursor-pointer items-center gap-3">
                  <input
                    type="checkbox"
                    className="accent-primary h-5 w-5"
                    checked={Boolean(history[key])}
                    onChange={(e) => setHistory({ ...history, [key]: e.target.checked })}
                  />
                  {label}
                </label>
              ))}
            </div>
          </fieldset>
        ))}

        <fieldset className="mt-5">
          <legend className="text-[1.1rem] font-semibold">{t('ผลเลือด', 'Blood results')}</legend>
          <div className="mt-2 grid grid-cols-2 gap-4 sm:grid-cols-3">
            {LABS.map(([key, label, unit]) => (
              <label key={key}>
                {label} <span className="text-ink-muted text-[0.9rem]">({unit})</span>
                <input
                  type="number"
                  min={0}
                  step="any"
                  className="field tnum mt-1"
                  value={lab[key] ?? ''}
                  onChange={(e) => setLab({ ...lab, [key]: num(e.target.value) })}
                />
              </label>
            ))}
          </div>
        </fieldset>

        {score && (
          <p className="bg-sunken tnum mt-5 rounded-lg px-4 py-3">
            FIB-4 {t('ได้', 'is')} <strong>{score.score.toFixed(2)}</strong> {t('ความเสี่ยงพังผืด', 'fibrosis risk: ')}
            {score.tier}
          </p>
        )}

        <div className="mt-6 flex gap-3">
          <button className="btn btn-primary">{t('ใช้ข้อมูลนี้', 'Use this data')}</button>
          <button type="button" className="btn btn-quiet" onClick={() => onSave(null)}>
            {t('ล้างข้อมูล', 'Clear')}
          </button>
        </div>
      </form>
    </Dialog>
  )
}
