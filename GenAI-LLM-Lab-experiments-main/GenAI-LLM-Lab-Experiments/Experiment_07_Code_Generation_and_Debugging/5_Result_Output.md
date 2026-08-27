# Experiment 7: Result and Output

## Sample Terminal Output
```text
Loading Salesforce/codegen-350M-mono model and tokenizer...

============================================================
1. CODE GENERATION FROM NATURAL LANGUAGE SPECIFICATION
============================================================
Prompt:
 # Write a Python function to check if a number is prime
def is_prime(n):

Generated Code:
# Write a Python function to check if a number is prime
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True

============================================================
2. CODE DEBUGGING AND BUG FIXING
============================================================
Faulty Input:
 # The following function should return the factorial of n, but has a bug. Fix it.
def factorial(n):
    result = 0
    for i in range(1, n+1):
        result = result * i
    return result

# Corrected function:
def factorial_fixed(n):

Debugged Output:
# Corrected function:
def factorial_fixed(n):
    result = 1
    for i in range(1, n+1):
        result = result * i
    return result
```

## Result
The code LLM generated syntactically and semantically correct Python code from docstrings and corrected initialization bugs in faulty implementations.
