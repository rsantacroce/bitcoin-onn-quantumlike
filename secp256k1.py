"""
Secp256k1 Elliptic Curve Implementation

Pure Python implementation of the secp256k1 curve used in Bitcoin.
Provides point arithmetic and scalar multiplication needed for ECDLP evaluation.

Curve: y^2 = x^3 + 7  (mod p)
"""

from functools import lru_cache
from typing import Optional, Tuple

# Type alias for elliptic curve points (None = point at infinity)
Point = Optional[Tuple[int, int]]


class Secp256k1:
    """
    secp256k1 elliptic curve parameters and operations.

    All arithmetic is done mod p (field) or mod n (scalar/order).
    Uses affine coordinates with the point at infinity represented as None.
    """

    # Field prime
    p = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F

    # Curve coefficients: y^2 = x^3 + ax + b
    a = 0
    b = 7

    # Generator point
    Gx = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
    Gy = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8

    # Order of the generator (number of points in the subgroup)
    n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141

    # Cofactor
    h = 1

    @classmethod
    def is_on_curve(cls, point: Point) -> bool:
        """Check if a point lies on the curve."""
        if point is None:
            return True
        x, y = point
        lhs = pow(y, 2, cls.p)
        rhs = (pow(x, 3, cls.p) + cls.b) % cls.p
        return lhs == rhs

    @classmethod
    def _mod_inv(cls, a: int, m: int) -> int:
        """Modular inverse using Fermat's little theorem (m must be prime)."""
        return pow(a, m - 2, m)

    @classmethod
    def point_add(cls, P: Point, Q: Point) -> Point:
        """
        Add two points on the curve.

        Handles:
        - Identity (point at infinity)
        - Point doubling (P == Q)
        - Inverse points (P + (-P) = O)
        - General addition
        """
        if P is None:
            return Q
        if Q is None:
            return P

        x1, y1 = P
        x2, y2 = Q

        # P + (-P) = O (point at infinity)
        if x1 == x2 and (y1 + y2) % cls.p == 0:
            return None

        if x1 == x2 and y1 == y2:
            # Point doubling
            num = (3 * x1 * x1 + cls.a) % cls.p
            den = (2 * y1) % cls.p
        else:
            # General addition
            num = (y2 - y1) % cls.p
            den = (x2 - x1) % cls.p

        lam = (num * cls._mod_inv(den, cls.p)) % cls.p

        x3 = (lam * lam - x1 - x2) % cls.p
        y3 = (lam * (x1 - x3) - y1) % cls.p

        return (x3, y3)

    @classmethod
    def point_neg(cls, P: Point) -> Point:
        """Negate a point: -(x, y) = (x, -y mod p)."""
        if P is None:
            return None
        x, y = P
        return (x, (-y) % cls.p)

    @classmethod
    def scalar_mult(cls, k: int, P: Point) -> Point:
        """
        Scalar multiplication using double-and-add.

        Computes k * P where k is a positive integer.
        Time complexity: O(log k) point operations.
        """
        if k == 0 or P is None:
            return None

        k = k % cls.n
        if k == 0:
            return None

        result: Point = None
        addend: Point = P

        while k > 0:
            if k & 1:
                result = cls.point_add(result, addend)
            addend = cls.point_add(addend, addend)
            k >>= 1

        return result

    # ----- Precomputed table for fast k*G -----
    _g_table_built = False
    _g_table: dict = {}  # {k: point} for small k, plus powers of 2

    @classmethod
    def _ensure_g_table(cls) -> None:
        """Build a precomputed table of 2^i * G for i in 0..255."""
        if cls._g_table_built:
            return
        G = (cls.Gx, cls.Gy)
        current = G
        for i in range(256):
            cls._g_table[i] = current
            current = cls.point_add(current, current)
        cls._g_table_built = True

    @classmethod
    def scalar_mult_g(cls, k: int) -> Point:
        """
        Fast scalar multiplication k*G using precomputed table.

        About 2x faster than generic scalar_mult for the generator point.
        """
        if k == 0:
            return None
        k = k % cls.n
        if k == 0:
            return None

        cls._ensure_g_table()

        result: Point = None
        i = 0
        while k > 0:
            if k & 1:
                result = cls.point_add(result, cls._g_table[i])
            k >>= 1
            i += 1
        return result

    @classmethod
    def generator(cls) -> Point:
        """Return the generator point G."""
        return (cls.Gx, cls.Gy)

    @classmethod
    def generate_keypair(cls, private_key: Optional[int] = None) -> Tuple[int, Point]:
        """
        Generate a keypair.

        Args:
            private_key: If provided, use this as the private key.
                         Otherwise would need a random source (not implemented here).

        Returns:
            (private_key, public_key_point)
        """
        if private_key is None:
            raise ValueError("Random key generation not implemented; provide a private key.")

        if not (1 <= private_key < cls.n):
            raise ValueError(f"Private key must be in [1, n-1]")

        public_key = cls.scalar_mult_g(private_key)
        return private_key, public_key

    @classmethod
    def public_key_to_bytes(cls, point: Point, compressed: bool = True) -> bytes:
        """Serialize a public key point to bytes."""
        if point is None:
            raise ValueError("Cannot serialize point at infinity")

        x, y = point
        if compressed:
            prefix = b'\x02' if y % 2 == 0 else b'\x03'
            return prefix + x.to_bytes(32, 'big')
        else:
            return b'\x04' + x.to_bytes(32, 'big') + y.to_bytes(32, 'big')
