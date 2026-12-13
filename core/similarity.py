
import math


def cosine_similarity(
    first: list[float],
    second: list[float],
) -> float:

    if not first or not second:
        raise ValueError(
            "Vectors cannot be empty"
        )

    if len(first) != len(second):
        raise ValueError(
            "Vectors must have matching dimensions"
        )

    for vector in (first, second):
        if any(
            type(value) not in (int, float)
            for value in vector
        ):
            raise ValueError(
                "Vector values must be numeric"
            )

        if not all(
            math.isfinite(value)
            for value in vector
        ):
            raise ValueError(
                "Vector values must be finite"
            )

    first_norm = math.hypot(*first)
    second_norm = math.hypot(*second)

    if first_norm == 0 or second_norm == 0:
        raise ValueError(
            "Cannot compare zero vectors"
        )

    if not (
        math.isfinite(first_norm)
        and math.isfinite(second_norm)
    ):
        raise ValueError(
            "Vector magnitude must be finite"
        )

    similarity = math.fsum(
        (a / first_norm) * (b / second_norm)
        for a, b in zip(first, second)
    )

    return max(
        -1.0,
        min(1.0, similarity),
    )
