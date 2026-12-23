use std::ops::{Add, AddAssign, Mul};

use num_complex::Complex64;

/// A 2×2 complex matrix: a station response, a coherency or a full-polarisation visibility.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Jones(pub [[Complex64; 2]; 2]);

impl Jones {
    /// The identity matrix.
    pub const IDENTITY: Self = Self([
        [Complex64::ONE, Complex64::ZERO],
        [Complex64::ZERO, Complex64::ONE],
    ]);

    /// Conjugate transpose.
    #[must_use]
    pub fn adjoint(self) -> Self {
        let Self([[a, b], [c, d]]) = self;
        Self([[a.conj(), c.conj()], [b.conj(), d.conj()]])
    }

    /// Projection onto the Hermitian matrices, `(M + Mᴴ) / 2`.
    #[must_use]
    pub fn hermitian_part(self) -> Self {
        (self + self.adjoint()) * Complex64::from(0.5)
    }

    /// The four elements in the order XX, XY, YX, YY.
    #[must_use]
    pub const fn elements(self) -> [Complex64; 4] {
        let Self([[xx, xy], [yx, yy]]) = self;
        [xx, xy, yx, yy]
    }
}

impl Add for Jones {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| {
            std::array::from_fn(|j| self.0[i][j] + other.0[i][j])
        }))
    }
}

impl AddAssign for Jones {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Mul for Jones {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| {
            std::array::from_fn(|j| self.0[i][0] * other.0[0][j] + self.0[i][1] * other.0[1][j])
        }))
    }
}

impl Mul<Complex64> for Jones {
    type Output = Self;

    fn mul(self, factor: Complex64) -> Self {
        Self(self.0.map(|row| row.map(|element| element * factor)))
    }
}
