from pydantic import BaseModel, Field
from typing import Optional


class PrescriptionData(BaseModel):
    rx_number: Optional[str] = Field(None, description="Prescription number (Rx#), typically 10-11 digits")
    patient_name: Optional[str] = None
    patient_dob: Optional[str] = None
    patient_address: Optional[str] = None
    prescriber_name: Optional[str] = None
    prescriber_npi: Optional[str] = Field(None, description="National Provider Identifier, 10 digits")
    prescriber_dea: Optional[str] = Field(None, description="DEA number for controlled substances")
    prescription_date: Optional[str] = None
    medication_name: Optional[str] = None
    medication_strength: Optional[str] = None
    medication_quantity: Optional[str] = None
    medication_form: Optional[str] = Field(None, description="tablet, capsule, solution, etc.")
    directions: Optional[str] = Field(None, description="Sig / directions for use")
    refills: Optional[str] = None
    daw_code: Optional[str] = Field(None, description="Dispense as written code (0-9)")
    confidence_notes: Optional[str] = Field(None, description="Model-flagged uncertainties")


class ExtractionResult(BaseModel):
    source_file: str
    page_number: int
    data: PrescriptionData
    raw_model_output: str
