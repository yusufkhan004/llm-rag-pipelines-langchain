from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
    name: str = 'nitish' #assign default value
    age: Optional[int] = None # to specify this parameter can be null, if not provided
    email: EmailStr
    cgpa: float = Field(gt=0, lt=10, default=5, description='A decimal value representing the cgpa of the student')

new_student = {'name':' sathish', 'age': '43', 'email': 'abc@gmail.com'} #since age is int, but inputs comes as '43', then pydanctic will do the internal type conversion using coerce

student = Student(**new_student)

print(type(student.name))
print(student['age'])
print(student)
student_json = student.model_dump_json()
print(student_json)





# PYDANTIC
# - Default values
# - optional fields
# - coerce
# - Builtin validation -> for e.g. = email validation
# - Field function -> defualt values, constraint, description, regex
# - expression
# - returns pydantic object -> convert to json/dict