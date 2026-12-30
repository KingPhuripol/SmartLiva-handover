"""Report draft in fixed sentences from the readers' findings. No language model is involved."""

from typing import List, Literal, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from src.lang import t
from src.workflow.specialists.fatty_liver import MEANING
from src.workflow.specialists.fibrosis_risk import HEADLINE

router = APIRouter(prefix="/api/v1/report", tags=["Report draft"])

LESIONS = {
    "Benign": ("ลักษณะเข้าได้กับก้อนไม่ร้าย", "looks benign"),
    "Malignant": ("สงสัยเนื้อร้าย", "suspected malignancy"),
    "FFC": ("ไขมันสะสมเฉพาะที่ (FFC)", "focal fat (FFC)"),
    "FFS": ("บริเวณเว้นไขมัน (FFS)", "focal fat sparing (FFS)"),
    "HCC": ("สงสัย HCC", "suspected HCC"),
    "CCA": ("สงสัย CCA", "suspected CCA"),
    "Cyst": ("ถุงน้ำ (Cyst)", "cyst"),
    "Hemangioma": ("Hemangioma", "hemangioma"),
    "Dysplastic": ("Dysplastic nodule", "dysplastic nodule"),
    "Metastasis": ("สงสัยมะเร็งแพร่กระจายมาที่ตับ", "suspected metastasis"),
    "Calcification": ("หินปูน (Calcification)", "calcification"),
    "Abscess": ("สงสัยฝีในตับ", "suspected abscess"),
}


class Findings(BaseModel):
    """``fibrosis`` is set only when the physician gave a stage. Otherwise a risk group comes from FibroScan
    (``fibrosis_kpa`` is set) or from blood results, never from the image.

    ``steatosis`` with "น่าจะ" or "Likely" comes from the model. Without it, the physician said so.
    """

    fibrosis_risk: Optional[Literal["low", "intermediate", "high"]] = None
    fibrosis_kpa: Optional[float] = Field(default=None, gt=0, le=100)
    fibrosis: Optional[Literal["F0", "F1", "F2", "F3", "F4"]] = None
    steatosis: Optional[str] = Field(default=None, pattern=r"^((น่าจะ|Likely) )?S[0-3]$")
    lesions: Optional[List[str]] = Field(default=None, max_length=50)
    fluke: Optional[Literal["Positive", "Negative"]] = None


class Draft(BaseModel):
    text: str


def template(f: Findings) -> str:
    """Findings in fixed sentences. A missing finding is stated, never assumed normal."""
    lines = [
        t(f"พังผืด: ระดับ {f.fibrosis} ตามที่แพทย์ระบุ", f"Fibrosis: stage {f.fibrosis}, given by the physician")
        if f.fibrosis
        else t("พังผืด: ", "Fibrosis: ")
        + t(*HEADLINE[f.fibrosis_risk])
        + (t(f" จากค่า FibroScan {f.fibrosis_kpa:g} kPa", f" from FibroScan, {f.fibrosis_kpa:g} kPa") if f.fibrosis_kpa else t(" คำนวณจากผลเลือดและ BMI (งานทดลอง)", ", calculated from blood results and BMI (experimental)"))
        if f.fibrosis_risk
        else t("พังผืด: ไม่ได้ประเมิน", "Fibrosis: not assessed")
    ]
    if not f.steatosis:
        lines.append(t("ไขมันในตับ: ไม่ได้ประเมิน", "Liver fat: not assessed"))
    else:
        grade, by_model = f.steatosis[-2:], " " in f.steatosis
        lines.append(
            t("ไขมันในตับ: ", "Liver fat: ")
            + (t("น่าจะ ", "likely ") if by_model else "")
            + f"{grade} ({t(*MEANING[grade])}) "
            + (t("จากการประเมินด้วยภาพ (งานทดลอง)", "read from the image (experimental)") if by_model else t("ตามที่แพทย์ระบุ", "given by the physician"))
        )
    if f.lesions is None:
        lines.append(t("รอยโรคเฉพาะที่: ไม่ได้ประเมิน", "Focal lesions: not assessed"))
    elif f.lesions:
        names = ", ".join(t(*LESIONS[x]) if x in LESIONS else x for x in f.lesions)
        lines.append(t(f"รอยโรคเฉพาะที่: ระบบระบุ {len(f.lesions)} ตำแหน่ง ได้แก่ {names}", f"Focal lesions: {len(f.lesions)} marked by the system: {names}"))
    else:
        lines.append(t("รอยโรคเฉพาะที่: ระบบไม่พบตำแหน่งที่ผ่านเกณฑ์", "Focal lesions: nothing passed the system's cut-off"))
    lines.append(
        {
            "Positive": t("พยาธิใบไม้ตับ: มีปัจจัยเสี่ยงจากข้อมูลที่กรอก", "Liver fluke: risk factors in the data entered"),
            "Negative": t("พยาธิใบไม้ตับ: ไม่พบปัจจัยเสี่ยงจากข้อมูลที่กรอก", "Liver fluke: no risk factor in the data entered"),
        }.get(f.fluke or "", t("พยาธิใบไม้ตับ: ไม่ได้ประเมิน", "Liver fluke: not assessed"))
    )
    if {"HCC", "CCA", "Malignant", "Metastasis"} & set(f.lesions or []):
        lines.append(t("ข้อเสนอ: พิจารณา CT หรือ MRI แบบฉีดสารทึบรังสีเพื่อยืนยันชนิดของรอยโรค", "Suggestion: consider contrast CT or MRI to confirm the lesion type"))
    elif f.fibrosis in ("F3", "F4") or (not f.fibrosis and f.fibrosis_risk in ("intermediate", "high") and not f.fibrosis_kpa):
        lines.append(t("ข้อเสนอ: พิจารณายืนยันด้วย elastography", "Suggestion: consider confirming with elastography"))
    return "\n".join(lines)


@router.post("/draft", response_model=Draft)
def draft_report(f: Findings) -> Draft:
    return Draft(text=template(f))
