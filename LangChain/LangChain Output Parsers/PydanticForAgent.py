from pydantic import BaseModel, EmailStr, AnyUrl, Field, field_validator, model_validator, computed_field, ne
from typing import List, Dict, Optional, Annotated

class Patient(BaseModel):
    name: str
    email: EmailStr
    age: int
    height: float
    weight: float
    married: bool
    allergies: List[str]
    contact_details: Dict[str, str]

    @field_validator('email')
    @classmethod
    def email_validators(cls, value):
        valid_domains = ['hdfc.com', 'icici.com']
        #abc@gmail.com
        domain_name = value.split('@')[-1]

        if(domain_name not in valid_domains):
            raise ValueError('Not a valid domain')

        return value

    @model_validator(mode='after')
    def validate_emergency_contact(cls, model):
        if model.age > 60 and 'emergency' not in model.contact_details:
            raise ValueError('Patients older than 60  must have an emergency contact')

    @computed_field
    @property
    def bmi(self) -> float:
        bmi = round(self.weight/self.height**2,2)
        return bmi

def add_patient_data(patient: Patient):
    print(patient.name)
    print(patient.email)
    print(patient.age)
    print(patient.height)
    print(patient.weight)
    print(patient.married)
    print(patient.allergies)
    print(patient.contact_details)
    print("BMI: ", patient.bmi)
    print('data added successfully to the databases')

patient_data = {
    "name": "Anonymous",
    "email": "Anonymous@hdfc.com",
    "age": "15",
    "height": 1.75,
    "weight": 70.5,
    "married": 'false',
    "allergies": ["patient", "shellfish"],
    "contact_details": {"phone":" 123-456-7890", "emergency": "0987-0977-89797"}
}

patient1 = Patient(**patient_data)

add_patient_data(patient1)

