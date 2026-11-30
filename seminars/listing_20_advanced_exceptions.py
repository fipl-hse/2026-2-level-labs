"""
Programming 2026.

Seminar 15.

Advanced Exception Handling: system exceptions, resilient console programs,
finally and return, Railway Oriented Programming, exception-handling decorators.
"""

from functools import wraps
from typing import Any, Callable

# 1. Exception hierarchy
#
# BaseException
# +-- KeyboardInterrupt
# +-- SystemExit
# +-- GeneratorExit
# +-- Exception
#     +-- EOFError
#     +-- ValueError
#     +-- OSError
#     +-- RuntimeError
#
# Except Exception does not catch KeyboardInterrupt or SystemExit.
# Bare except and except BaseException catch both, but should rarely be used.
# EOFError is an ordinary Exception, despite being relevant to console input.


def demonstrate_system_exceptions() -> None:
    """
    Simulate termination signals without stopping the seminar.

    Returns:
        None: None
    """
    for error in (ValueError("bad input"), KeyboardInterrupt(), SystemExit(2), EOFError()):
        try:
            raise error
        except Exception as caught:
            print("Ordinary exception:", type(caught).__name__)
        except KeyboardInterrupt:
            print("Interrupted by user")
        except SystemExit as caught:
            print("Exit code:", caught.code)


demonstrate_system_exceptions()


# 2. A long-running console application


def calculator_v1() -> None:
    """
    An exception terminates the loop when try is outside it.

    Returns:
        None: None
    """
    try:
        while True:
            raw = input("Integer (or quit): ")
            if raw == "quit":
                break
            print(100 / int(raw))
    except (ValueError, ZeroDivisionError) as error:
        print("Error:", error)


# calculator_v1()


def calculator_v2() -> None:
    """
    An exception terminates only the current iteration.

    Returns:
        None: None
    """
    while True:
        try:
            raw = input("Integer (or quit): ")
            if raw == "quit":
                break
            print(100 / int(raw))
        except (ValueError, ZeroDivisionError) as error:
            print("Error:", error)


# calculator_v2()


def calculator_v3() -> None:
    """
    Anti-example: even Ctrl+C is caught by BaseException.

    Returns:
        None: None
    """
    while True:
        try:
            raw = input("Integer (or quit): ")
            if raw == "quit":
                break
            print(100 / int(raw))
        except BaseException as error:
            print("Caught:", type(error).__name__, error)


# calculator_v3()  # Use quit to exit; EOF may cause repeated errors.


def calculator_v4() -> None:
    """
    Recover from input errors, but respect termination signals.

    Returns:
        None: None
    """
    while True:
        try:
            raw = input("Integer (or quit): ")
            if raw == "quit":
                break
            print(100 / int(raw))
        except ValueError:
            print("Expected an integer")
        except ZeroDivisionError:
            print("Zero is not allowed")
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break


# calculator_v4()


# 3. Finally and return


def return_from_try() -> int:
    """
    Cleanup runs before the caller receives the result.

    Returns:
        int: The integer 10, after cleanup
    """
    try:
        print("try")
        return 10
    finally:
        print("finally")


print(return_from_try())


def suppress_error() -> int:
    """
    Anti-example: return in finally can suppress an exception.

    Returns:
        int: The integer 0, with the exception suppressed
    """
    try:
        raise ValueError("Lost error")
    finally:
        return 0


print(suppress_error())


def read_file(filename: str) -> str:
    """
    Close only a successfully opened file, even if reading fails.

    Args:
        filename (str): Filename to read

    Returns:
        str: File contents
    """
    file = open(filename, encoding="utf-8")
    try:
        return file.read()
    finally:
        file.close()


print(read_file(__file__)[:80])


# 4. Railway Oriented Programming (ROP)
#
#                 parse       validate       calculate
# Success -------->[ ]---------->[ ]---------->[ ]------> value
#                   |             |             |
# Failure ----------+-------------+-------------+------> None
#
# Each step returns a value or None to signal an expected failure.
# Once a step returns None, subsequent steps are skipped.


def parse_integer(raw: str) -> int | None:
    """
    Convert expected conversion errors into None.

    Args:
        raw (str): String to convert

    Returns:
        int | None: Converted integer or None if conversion fails
    """
    try:
        return int(raw)
    except ValueError:
        return None


print(parse_integer("4"))
print(parse_integer("abc"))


def require_positive(number: int) -> int | None:
    """
    Reject non-positive numbers.

    Args:
        number (int): Integer to validate

    Returns:
        int | None: Original integer if positive, otherwise None
    """
    if number <= 0:
        return None
    return number


print(require_positive(4))
print(require_positive(0))


def reciprocal(number: int) -> float:
    """
    Calculate the reciprocal of a validated positive number.

    Args:
        number (int): Positive integer

    Returns:
        float: Reciprocal of the number
    """
    return 1 / number


print(reciprocal(4))


def pipeline(raw: str) -> float | None:
    """
    Compose operations using explicit checks.

    Args:
        raw (str): String to process

    Returns:
        float | None: Calculated reciprocal or None on expected failure
    """
    number = parse_integer(raw)
    if number is None:
        return None
    number = require_positive(number)
    if number is None:
        return None
    return reciprocal(number)


print(pipeline("4"))
print(pipeline("abc"))
print(pipeline("0"))
print(pipeline("-5"))


# 5. Exception-handling decorators
#
# @decorator
# def function(...): ...
# is equivalent to function = decorator(function).
# The decorator defines the policy; the wrapped function performs the work.


def trace_call(function: Callable[..., Any]) -> Callable[..., Any]:
    """
    Demonstrate the structure of a decorator and cleanup on failure.

    Args:
        function (Callable[..., Any]): Function to decorate

    Returns:
        Callable[..., Any]: Wrapped function with tracing and cleanup
    """

    @wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """
        Call the wrapped function and print tracing messages.

        Args:
            *args (Any): Positional arguments of the wrapped function
            **kwargs (Any): Keyword arguments of the wrapped function

        Returns:
            Any: Result of the wrapped function
        """
        print("Running:", function.__name__)
        try:
            return function(*args, **kwargs)
        finally:
            print("Finished:", function.__name__)

    return wrapper


@trace_call
def divide(a: float, b: float) -> float:
    """
    Divide two numbers, leaving error handling to the caller.

    Args:
        a (float): Dividend
        b (float): Divisor

    Returns:
        float: Quotient of a and b
    """
    return a / b


print(divide(10, 2))
try:
    divide(10, 0)
except ZeroDivisionError as error:
    print("Error:", error)


# TASKS /////////////////////////////////////////////////////////////


# Task 1:
def inspect_exception(error: BaseException) -> str:
    """
    Raise the supplied error and classify it using except blocks, not isinstance.

    Args:
        error (BaseException): Exception to raise and classify

    Returns:
        str: Classification of the supplied exception

    Requirements:
        - KeyboardInterrupt -> 'interrupt'.
        - SystemExit -> 'exit'. Print its code.
        - EOFError -> 'eof'.
        - Other Exception subclasses -> 'error'.
        - Do not intercept GeneratorExit.
    """
    # student implementation goes here


# inspect_exception(KeyboardInterrupt()) -> 'interrupt'
# inspect_exception(SystemExit(7)) -> 'exit', prints 7
# inspect_exception(EOFError()) -> 'eof'
# inspect_exception(ValueError()) -> 'error'


# Task 2:
def word_counter_console() -> None:
    """
    Implement an interactive word counter using while True.

    Returns:
        None: None

    Requirements:
        - Read a line of text in each iteration.
        - Print the number of whitespace-separated words.
        - Raise ValueError for empty or whitespace-only input.
        - Handle ValueError and continue to the next iteration.
        - Exit on 'quit', KeyboardInterrupt or EOFError.
        - Print 'Session finished' exactly once using finally.
        - Do not swallow SystemExit or unexpected exceptions.
    """
    # student implementation goes here


# Example session:
# > hello world
# 2
# >
# Empty text
# > Python
# 1
# > quit
# Session finished


# Task 3:


def save_text(filename: str, text: str) -> int:
    """
    Write text to a file and return the number of characters written.

    Args:
        filename (str): Filename to write to
        text (str): Text to write

    Returns:
        int: Number of characters written

    Requirements:
        - Open the file in text write mode with UTF-8 encoding.
        - Use try/finally, not with, for this exercise.
        - Close a successfully opened file even if write fails.
        - Do not hide OSError and do not return from finally.
        - Explain why opening the file before try is appropriate here.
    """
    # student implementation goes here


# Task 4:
def parse_tokens(raw: str) -> list[str] | None:
    """
    Split text into tokens; return None if there are none.

    Args:
        raw (str): Text to split

    Returns:
        list[str] | None: Tokens or None if the text is empty
    """
    # student implementation goes here


def filter_tokens(tokens: list[str]) -> list[str] | None:
    """
    Keep alphabetic tokens only; return None if none remain.

    Args:
        tokens (list[str]): Tokens to filter

    Returns:
        list[str] | None: Alphabetic tokens or None if none remain
    """
    # student implementation goes here


def count_tokens(tokens: list[str]) -> int:
    """
    Return the number of remaining tokens.

    Args:
        tokens (list[str]): Tokens to count

    Returns:
        int: Number of tokens
    """
    # student implementation goes here


def analyze_text(raw: str) -> int | None:
    """
    Compose the three steps using explicit checks.

    Args:
        raw (str): Text to analyze

    Returns:
        int | None: Number of alphabetic tokens or None on expected failure

    Requirements:
        - Split text into tokens.
        - Remove tokens containing non-alphabetic characters.
        - Count remaining tokens.
        - Return None if parsing or filtering produces no tokens.
        - Use explicit None checks and return early after a failure.
    """
    # student implementation goes here


# analyze_text('hello world') -> 2
# analyze_text('hello 123 world') -> 2
# analyze_text('123 456') -> None
# analyze_text('') -> None


# Task 5:
def handle_console_errors(function: Callable[..., None]) -> Callable[..., int]:
    """
    Implement a decorator for a console entrypoint.

    Args:
        function (Callable[..., None]): Console entrypoint to decorate

    Returns:
        Callable[..., int]: Wrapped function returning an exit code

    Requirements:
        - Use functools.wraps and forward all arguments.
        - Call the original function exactly once.
        - Return 0 on success.
        - Catch ValueError: print the error and return 1.
        - Catch KeyboardInterrupt: print 'Interrupted by user' and return 1.
        - Print 'Console tool finished' using finally.
        - Let other exceptions propagate.
    """
    # student implementation goes here


# Apply @handle_console_errors after implementing it.
def run_console_tool(raw: str) -> None:
    """
    Convert a string to an integer and print it.

    Args:
        raw (str): String to convert

    Returns:
        None: None
    """
    print(int(raw))


# run_console_tool('42') -> 0
# run_console_tool('abc') -> 1


def main() -> None:
    """
    Module entrypoint
    """


if __name__ == "__main__":
    main()
