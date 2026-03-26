EXTRACTION_PROMPT = """\
You are a pharmacy prescription data extraction system. \
Extract all available information from this scanned prescription image into JSON format.

Return ONLY a JSON object with these exact keys (use null for any field not found or illegible):

{
  "rx_number": "prescription number (Rx#), typically 10-11 digits",
  "patient_name": "patient full name",
  "patient_dob": "date of birth in MM/DD/YYYY format",
  "patient_address": "patient full address",
  "prescriber_name": "prescribing doctor/provider name",
  "prescriber_npi": "National Provider Identifier, 10 digits",
  "prescriber_dea": "DEA number if present",
  "prescription_date": "date prescribed in MM/DD/YYYY format",
  "medication_name": "drug name",
  "medication_strength": "dosage strength with units",
  "medication_quantity": "quantity dispensed",
  "medication_form": "tablet, capsule, solution, etc.",
  "directions": "sig/directions for use",
  "refills": "number of refills authorized",
  "daw_code": "dispense as written code (0-9)",
  "confidence_notes": "note any fields that were partially illegible or uncertain"
}

Return ONLY the JSON object, no additional text."""
