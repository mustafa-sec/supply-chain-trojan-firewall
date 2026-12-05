/-
  TrojanFirewallProofs.lean: Pure Lean 4.36.0 (Init-Only, Zero Mathlib, Zero Sorry)
  Formal Mechanistic Verification of `Trojan-Subspace-Firewall`:
    1. Orthogonal projector algebra & complementary projector orthogonality
    2. Exact Pythagorean vector energy decomposition
    3. Exact Benign-Subspace Preservation (`P_B ((I - P_T) x) = P_B x`)
    4. Exact Bilateral LoRA Factor Excision (`(P_Y B)(A P_X) = P_Y (B A) P_X`),
       exact benign preservation (`(W_0 + dW_san) x = (W_0 + dW) x`),
       exact dormant output annihilation (`<v, dW_san x> = 0`),
       and exact dormant trigger input annihilation (`dW_san u = 0`)
    5. Exact Frobenius energy decomposition (`||W||_F^2 = ||P W||_F^2 + ||(I - P) W||_F^2`)
       and excision energy monotonicity
    6. Exact trigger-mode attenuation bound under cosine-squared alignment
    7. Trigger-free Dormant Output Energy soundness (immune to Type C Adaptive Stealth
       Frobenius-norm matching!)
-/

namespace TrojanFirewall

/-- Commutative ring with unity, formalized purely from Lean 4 `Init`. -/
class CommRing (R : Type) where
  zero : R
  one  : R
  add  : R → R → R
  neg  : R → R
  mul  : R → R → R
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  add_comm  : ∀ a b : R, add a b = add b a
  zero_add  : ∀ a : R, add zero a = a
  add_left_neg : ∀ a : R, add (neg a) a = zero
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  mul_comm  : ∀ a b : R, mul a b = mul b a
  one_mul   : ∀ a : R, mul one a = a
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)

/-- Ordered commutative ring (squares nonnegative, addition preserves `≤`). -/
class OrderedCommRing (R : Type) extends CommRing R where
  le : R → R → Prop
  le_refl  : ∀ a : R, le a a
  le_trans : ∀ a b c : R, le a b → le b c → le a c
  add_le_add_left  : ∀ a b c : R, le a b → le (add c a) (add c b)
  add_le_add_right : ∀ a b c : R, le a b → le (add a c) (add b c)
  neg_le_neg : ∀ a b : R, le a b → le (neg b) (neg a)
  sq_nonneg  : ∀ a : R, le zero (mul a a)

local notation "r0" => CommRing.zero
local notation "r1" => CommRing.one
local notation "radd" => CommRing.add
local notation "rneg" => CommRing.neg
local notation "rmul" => CommRing.mul

def rsub {R : Type} [CommRing R] (a b : R) : R := radd a (rneg b)

section RingBasics

variable {R : Type} [CommRing R]

theorem add_zero (a : R) : radd a r0 = a := by
  rw [CommRing.add_comm, CommRing.zero_add]

theorem add_right_neg (a : R) : radd a (rneg a) = r0 := by
  rw [CommRing.add_comm, CommRing.add_left_neg]

theorem mul_one (a : R) : rmul a r1 = a := by
  rw [CommRing.mul_comm, CommRing.one_mul]

theorem right_distrib (a b c : R) : rmul (radd a b) c = radd (rmul a c) (rmul b c) := by
  rw [CommRing.mul_comm, CommRing.left_distrib, CommRing.mul_comm c a, CommRing.mul_comm c b]

theorem add_left_cancel {a b c : R} (h : radd c a = radd c b) : a = b := by
  have h1 := congrArg (radd (rneg c)) h
  rw [← CommRing.add_assoc, CommRing.add_left_neg, CommRing.zero_add] at h1
  rw [← CommRing.add_assoc, CommRing.add_left_neg, CommRing.zero_add] at h1
  exact h1

theorem zero_mul (a : R) : rmul r0 a = r0 := by
  apply add_left_cancel (c := rmul r0 a)
  have h : radd (rmul r0 a) (rmul r0 a) = rmul (radd r0 r0) a := (right_distrib r0 r0 a).symm
  rw [h, add_zero, add_zero]

theorem mul_zero (a : R) : rmul a r0 = r0 := by
  rw [CommRing.mul_comm]
  exact zero_mul a

theorem neg_eq_of_add_eq_zero {a b : R} (h : radd a b = r0) : rneg a = b := by
  apply add_left_cancel (c := a)
  rw [add_right_neg, h]

theorem neg_zero : rneg (r0 : R) = r0 :=
  neg_eq_of_add_eq_zero (add_zero r0)

theorem neg_neg (a : R) : rneg (rneg a) = a :=
  neg_eq_of_add_eq_zero (CommRing.add_left_neg a)

theorem neg_add (a b : R) : rneg (radd a b) = radd (rneg a) (rneg b) := by
  apply neg_eq_of_add_eq_zero
  rw [CommRing.add_assoc, ← CommRing.add_assoc b (rneg a),
      CommRing.add_comm b (rneg a), CommRing.add_assoc,
      CommRing.add_comm b (rneg b), CommRing.add_left_neg,
      add_zero, add_right_neg]

theorem mul_neg (a b : R) : rmul a (rneg b) = rneg (rmul a b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← CommRing.left_distrib, add_right_neg, mul_zero]

theorem neg_mul (a b : R) : rmul (rneg a) b = rneg (rmul a b) := by
  rw [CommRing.mul_comm, mul_neg, CommRing.mul_comm]

theorem sub_self (a : R) : rsub a a = r0 := add_right_neg a

theorem sub_zero (a : R) : rsub a r0 = a := by
  unfold rsub
  rw [neg_zero, add_zero]

theorem zero_sub (a : R) : rsub r0 a = rneg a := CommRing.zero_add (rneg a)

theorem sub_add_cancel (a b : R) : radd (rsub a b) b = a := by
  unfold rsub
  rw [CommRing.add_assoc, CommRing.add_left_neg, add_zero]

theorem add_sub_cancel (a b : R) : rsub (radd a b) b = a := by
  unfold rsub
  rw [CommRing.add_assoc, add_right_neg, add_zero]

theorem mul_sub (a b c : R) : rmul a (rsub b c) = rsub (rmul a b) (rmul a c) := by
  unfold rsub
  rw [CommRing.left_distrib, mul_neg]

theorem sub_mul (a b c : R) : rmul (rsub a b) c = rsub (rmul a c) (rmul b c) := by
  unfold rsub
  rw [right_distrib, neg_mul]

theorem add_add_add_comm (a b c d : R) :
    radd (radd a b) (radd c d) = radd (radd a c) (radd b d) := by
  rw [CommRing.add_assoc, ← CommRing.add_assoc b c d, CommRing.add_comm b c,
      CommRing.add_assoc c b d, ← CommRing.add_assoc]

end RingBasics

/-! ## Finite Sums over `Fin n` -/

section FinSum

variable {R : Type} [CommRing R]

def finSum : (n : Nat) → (Fin n → R) → R
  | 0, _ => r0
  | n + 1, f => radd (finSum n (fun i => f i.castSucc)) (f (Fin.last n))

theorem finSum_congr {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem finSum_zero (n : Nat) : finSum n (fun _ => (r0 : R)) = r0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum, ih, add_zero]

theorem finSum_add {n : Nat} (f g : Fin n → R) :
    finSum n (fun i => radd (f i) (g i)) = radd (finSum n f) (finSum n g) := by
  induction n with
  | zero => simp only [finSum]; exact (add_zero r0).symm
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc), add_add_add_comm]

theorem finSum_neg {n : Nat} (f : Fin n → R) :
    finSum n (fun i => rneg (f i)) = rneg (finSum n f) := by
  induction n with
  | zero => simp only [finSum]; exact neg_zero.symm
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), neg_add]

theorem finSum_sub {n : Nat} (f g : Fin n → R) :
    finSum n (fun i => rsub (f i) (g i)) = rsub (finSum n f) (finSum n g) := by
  unfold rsub
  rw [finSum_add, finSum_neg]

theorem finSum_mul_left {n : Nat} (c : R) (f : Fin n → R) :
    finSum n (fun i => rmul c (f i)) = rmul c (finSum n f) := by
  induction n with
  | zero => simp only [finSum]; exact (mul_zero c).symm
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc)]
    exact (CommRing.left_distrib c _ _).symm

theorem finSum_mul_right {n : Nat} (f : Fin n → R) (c : R) :
    finSum n (fun i => rmul (f i) c) = rmul (finSum n f) c := by
  induction n with
  | zero => simp only [finSum]; exact (zero_mul c).symm
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc)]
    exact (right_distrib _ _ c).symm

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → R) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero n).symm
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j), ← finSum_add]

theorem castSucc_ne_last {n : Nat} (i : Fin n) : i.castSucc ≠ Fin.last n := by
  intro h
  have hv := congrArg Fin.val h
  simp only [Fin.val_castSucc, Fin.val_last] at hv
  exact Nat.ne_of_lt i.isLt hv

theorem finSum_ite_eq {n : Nat} (k : Fin n) (a : Fin n → R) :
    finSum n (fun i => if i = k then a i else r0) = a k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [finSum]
    by_cases hk : k = Fin.last n
    · subst hk
      have h0 : finSum n (fun i : Fin n => if i.castSucc = Fin.last n then a i.castSucc else r0) = r0 := by
        rw [finSum_congr (g := fun _ => r0) (fun i => by
          have hne : i.castSucc ≠ Fin.last n := castSucc_ne_last i
          simp [hne])]
        exact finSum_zero n
      rw [h0]
      simp only [↓reduceIte]
      exact CommRing.zero_add (a (Fin.last n))
    · have hlt : k.val < n := by
        have h1 : k.val < n + 1 := k.isLt
        have h2 : k.val ≠ n := fun hval => hk (Fin.ext hval)
        omega
      let k' : Fin n := ⟨k.val, hlt⟩
      have hkeq : k = k'.castSucc := Fin.ext rfl
      rw [hkeq]
      have hne : Fin.last n ≠ k'.castSucc := (castSucc_ne_last k').symm
      simp only [hne, ↓reduceIte]
      rw [add_zero]
      have hcongr : (fun i : Fin n => if i.castSucc = k'.castSucc then a i.castSucc else r0) =
                    (fun i : Fin n => if i = k' then a i.castSucc else r0) := by
        funext i
        by_cases hi : i = k'
        · subst hi; simp
        · have hi' : i.castSucc ≠ k'.castSucc := fun h => hi (Fin.castSucc_inj.mp h)
          simp [hi, hi']
      rw [hcongr]
      exact ih k' (fun i => a i.castSucc)

theorem finSum_ite_eq' {n : Nat} (k : Fin n) (a : Fin n → R) :
    finSum n (fun i => if k = i then a i else r0) = a k := by
  have h : (fun i => if k = i then a i else r0) = (fun i => if i = k then a i else r0) := by
    funext i
    by_cases hi : i = k
    · subst hi; simp
    · have hi' : k ≠ i := fun h => hi h.symm
      simp [hi, hi']
  rw [h]
  exact finSum_ite_eq k a

end FinSum

section OrderedFinSum

variable {R : Type} [OrderedCommRing R]

theorem finSum_nonneg {n : Nat} {f : Fin n → R} (hf : ∀ i, OrderedCommRing.le r0 (f i)) :
    OrderedCommRing.le r0 (finSum n f) := by
  induction n with
  | zero => exact OrderedCommRing.le_refl r0
  | succ n ih =>
    simp only [finSum]
    have h1 := ih (fun i => hf i.castSucc)
    have h2 := hf (Fin.last n)
    have h3 := OrderedCommRing.add_le_add_left r0 (f (Fin.last n)) (finSum n (fun i => f i.castSucc)) h2
    rw [add_zero] at h3
    exact OrderedCommRing.le_trans _ _ _ h1 h3

end OrderedFinSum

/-! ## Finite-Dimensional Vectors & Matrices over `CommRing R` -/

abbrev Vec (R : Type) (n : Nat) := Fin n → R
abbrev Mat (R : Type) (m n : Nat) := Fin m → Fin n → R

section LinAlg

variable {R : Type} [CommRing R]

def vecZero (n : Nat) : Vec R n := fun _ => r0
def vecAdd {n : Nat} (u v : Vec R n) : Vec R n := fun i => radd (u i) (v i)
def vecSub {n : Nat} (u v : Vec R n) : Vec R n := fun i => rsub (u i) (v i)

def dot {n : Nat} (u v : Vec R n) : R :=
  finSum n (fun i => rmul (u i) (v i))

def normSq {n : Nat} (v : Vec R n) : R := dot v v

def matZero (m n : Nat) : Mat R m n := fun _ _ => r0
def matId (n : Nat) : Mat R n n := fun i j => if i = j then r1 else r0
def matAdd {m n : Nat} (A B : Mat R m n) : Mat R m n := fun i j => radd (A i j) (B i j)
def matSub {m n : Nat} (A B : Mat R m n) : Mat R m n := fun i j => rsub (A i j) (B i j)
def matT {m n : Nat} (A : Mat R m n) : Mat R n m := fun i j => A j i

def matVec {m n : Nat} (A : Mat R m n) (x : Vec R n) : Vec R m :=
  fun i => finSum n (fun j => rmul (A i j) (x j))

def matMul {m k n : Nat} (A : Mat R m k) (B : Mat R k n) : Mat R m n :=
  fun i j => finSum k (fun t => rmul (A i t) (B t j))

def frobSq {m n : Nat} (A : Mat R m n) : R :=
  finSum m (fun i => finSum n (fun j => rmul (A i j) (A i j)))

/-- Orthogonal projection matrix: idempotent (`P * P = P`) and symmetric (`P^T = P`). -/
def IsOrthoProj {n : Nat} (P : Mat R n n) : Prop :=
  matMul P P = P ∧ matT P = P

/-- Complementary orthogonal projector `I - P`. -/
def complProj {n : Nat} (P : Mat R n n) : Mat R n n := matSub (matId n) P

/-! ### Basic Matrix & Inner-Product Identities -/

theorem dot_comm {n : Nat} (u v : Vec R n) : dot u v = dot v u := by
  unfold dot
  exact finSum_congr (fun i => CommRing.mul_comm (u i) (v i))

theorem dot_add_left {n : Nat} (u v w : Vec R n) :
    dot (vecAdd u v) w = radd (dot u w) (dot v w) := by
  unfold dot vecAdd
  rw [← finSum_add]
  exact finSum_congr (fun i => right_distrib (u i) (v i) (w i))

theorem dot_add_right {n : Nat} (u v w : Vec R n) :
    dot u (vecAdd v w) = radd (dot u v) (dot u w) := by
  rw [dot_comm, dot_add_left, dot_comm v u, dot_comm w u]

theorem dot_zero_right {n : Nat} (u : Vec R n) : dot u (vecZero n) = r0 := by
  unfold dot vecZero
  rw [finSum_congr (fun i => mul_zero (u i))]
  exact finSum_zero n

theorem dot_matVec_adj {m n : Nat} (A : Mat R m n) (u : Vec R m) (v : Vec R n) :
    dot u (matVec A v) = dot (matVec (matT A) u) v := by
  unfold dot matVec matT
  calc
    finSum m (fun i => rmul (u i) (finSum n (fun j => rmul (A i j) (v j))))
      = finSum m (fun i => finSum n (fun j => rmul (u i) (rmul (A i j) (v j)))) :=
        finSum_congr (fun i => (finSum_mul_left (u i) _).symm)
    _ = finSum n (fun j => finSum m (fun i => rmul (u i) (rmul (A i j) (v j)))) :=
        finSum_comm _
    _ = finSum n (fun j => finSum m (fun i => rmul (rmul (A i j) (u i)) (v j))) :=
        finSum_congr (fun j => finSum_congr (fun i => by
          rw [← CommRing.mul_assoc, CommRing.mul_comm (u i) (A i j)]))
    _ = finSum n (fun j => rmul (finSum m (fun i => rmul (A i j) (u i))) (v j)) :=
        finSum_congr (fun j => finSum_mul_right _ (v j))

theorem matVec_id {n : Nat} (x : Vec R n) : matVec (matId n) x = x := by
  funext i
  unfold matVec matId
  have h : (fun j : Fin n => rmul (if i = j then r1 else r0) (x j)) =
           (fun j : Fin n => if i = j then x j else r0) := by
    funext j
    by_cases hij : i = j
    · simp [hij, CommRing.one_mul]
    · simp [hij, zero_mul]
  rw [h]
  exact finSum_ite_eq' i x

theorem matVec_zero {m n : Nat} (x : Vec R n) : matVec (matZero m n) x = vecZero m := by
  funext i
  unfold matVec matZero vecZero
  rw [finSum_congr (fun j => zero_mul (x j))]
  exact finSum_zero n

theorem matVec_matZero_vec {m n : Nat} (A : Mat R m n) : matVec A (vecZero n) = vecZero m := by
  funext i
  unfold matVec vecZero
  rw [finSum_congr (fun j => mul_zero (A i j))]
  exact finSum_zero n

theorem matVec_add {m n : Nat} (A B : Mat R m n) (x : Vec R n) :
    matVec (matAdd A B) x = vecAdd (matVec A x) (matVec B x) := by
  funext i
  unfold matVec matAdd vecAdd
  rw [← finSum_add]
  exact finSum_congr (fun j => right_distrib (A i j) (B i j) (x j))

theorem matVec_sub {m n : Nat} (A B : Mat R m n) (x : Vec R n) :
    matVec (matSub A B) x = vecSub (matVec A x) (matVec B x) := by
  funext i
  unfold matVec matSub vecSub
  rw [← finSum_sub]
  exact finSum_congr (fun j => sub_mul (A i j) (B i j) (x j))

theorem matVec_vecAdd {m n : Nat} (A : Mat R m n) (x y : Vec R n) :
    matVec A (vecAdd x y) = vecAdd (matVec A x) (matVec A y) := by
  funext i
  unfold matVec vecAdd
  rw [← finSum_add]
  exact finSum_congr (fun j => CommRing.left_distrib (A i j) (x j) (y j))

theorem matVec_matMul {m k n : Nat} (A : Mat R m k) (B : Mat R k n) (x : Vec R n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  unfold matVec matMul
  calc
    finSum n (fun j => rmul (finSum k (fun t => rmul (A i t) (B t j))) (x j))
      = finSum n (fun j => finSum k (fun t => rmul (rmul (A i t) (B t j)) (x j))) :=
        finSum_congr (fun j => (finSum_mul_right _ (x j)).symm)
    _ = finSum k (fun t => finSum n (fun j => rmul (rmul (A i t) (B t j)) (x j))) :=
        finSum_comm _
    _ = finSum k (fun t => finSum n (fun j => rmul (A i t) (rmul (B t j) (x j)))) :=
        finSum_congr (fun t => finSum_congr (fun j => CommRing.mul_assoc (A i t) (B t j) (x j)))
    _ = finSum k (fun t => rmul (A i t) (finSum n (fun j => rmul (B t j) (x j)))) :=
        finSum_congr (fun t => finSum_mul_left (A i t) _)

theorem matMul_assoc {m k p n : Nat} (A : Mat R m k) (B : Mat R k p) (C : Mat R p n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  unfold matMul
  calc
    finSum p (fun t => rmul (finSum k (fun s => rmul (A i s) (B s t))) (C t j))
      = finSum p (fun t => finSum k (fun s => rmul (rmul (A i s) (B s t)) (C t j))) :=
        finSum_congr (fun t => (finSum_mul_right _ (C t j)).symm)
    _ = finSum k (fun s => finSum p (fun t => rmul (rmul (A i s) (B s t)) (C t j))) :=
        finSum_comm _
    _ = finSum k (fun s => finSum p (fun t => rmul (A i s) (rmul (B s t) (C t j)))) :=
        finSum_congr (fun s => finSum_congr (fun t => CommRing.mul_assoc (A i s) (B s t) (C t j)))
    _ = finSum k (fun s => rmul (A i s) (finSum p (fun t => rmul (B s t) (C t j)))) :=
        finSum_congr (fun s => finSum_mul_left (A i s) _)

theorem matMul_id_left {m n : Nat} (A : Mat R m n) : matMul (matId m) A = A := by
  funext i j
  unfold matMul matId
  have h : (fun t : Fin m => rmul (if i = t then r1 else r0) (A t j)) =
           (fun t : Fin m => if i = t then A t j else r0) := by
    funext t
    by_cases hit : i = t
    · simp [hit, CommRing.one_mul]
    · simp [hit, zero_mul]
  rw [h]
  exact finSum_ite_eq' i (fun t => A t j)

theorem matMul_id_right {m n : Nat} (A : Mat R m n) : matMul A (matId n) = A := by
  funext i j
  unfold matMul matId
  have h : (fun t : Fin n => rmul (A i t) (if t = j then r1 else r0)) =
           (fun t : Fin n => if t = j then A i t else r0) := by
    funext t
    by_cases htj : t = j
    · simp [htj, mul_one]
    · simp [htj, mul_zero]
  rw [h]
  exact finSum_ite_eq j (fun t => A i t)

theorem matMul_add_left {m k n : Nat} (A B : Mat R m k) (C : Mat R k n) :
    matMul (matAdd A B) C = matAdd (matMul A C) (matMul B C) := by
  funext i j
  unfold matMul matAdd
  rw [← finSum_add]
  exact finSum_congr (fun t => right_distrib (A i t) (B i t) (C t j))

theorem matMul_add_right {m k n : Nat} (A : Mat R m k) (B C : Mat R k n) :
    matMul A (matAdd B C) = matAdd (matMul A B) (matMul A C) := by
  funext i j
  unfold matMul matAdd
  rw [← finSum_add]
  exact finSum_congr (fun t => CommRing.left_distrib (A i t) (B t j) (C t j))

theorem matMul_sub_left {m k n : Nat} (A B : Mat R m k) (C : Mat R k n) :
    matMul (matSub A B) C = matSub (matMul A C) (matMul B C) := by
  funext i j
  unfold matMul matSub
  rw [← finSum_sub]
  exact finSum_congr (fun t => sub_mul (A i t) (B i t) (C t j))

theorem matMul_sub_right {m k n : Nat} (A : Mat R m k) (B C : Mat R k n) :
    matMul A (matSub B C) = matSub (matMul A B) (matMul A C) := by
  funext i j
  unfold matMul matSub
  rw [← finSum_sub]
  exact finSum_congr (fun t => mul_sub (A i t) (B t j) (C t j))

theorem matSub_self {m n : Nat} (A : Mat R m n) : matSub A A = matZero m n := by
  funext i j; exact sub_self (A i j)

theorem matSub_zero {m n : Nat} (A : Mat R m n) : matSub A (matZero m n) = A := by
  funext i j; exact sub_zero (A i j)

theorem matAdd_zero_left {m n : Nat} (A : Mat R m n) : matAdd (matZero m n) A = A := by
  funext i j; exact CommRing.zero_add (A i j)

theorem matAdd_zero_right {m n : Nat} (A : Mat R m n) : matAdd A (matZero m n) = A := by
  funext i j; exact add_zero (A i j)

theorem matT_id (n : Nat) : matT (matId n : Mat R n n) = matId n := by
  funext i j
  unfold matT matId
  by_cases h : i = j
  · subst h; simp
  · have h' : j ≠ i := fun hji => h hji.symm
    simp [h, h']

theorem matT_sub {m n : Nat} (A B : Mat R m n) :
    matT (matSub A B) = matSub (matT A) (matT B) := by
  funext i j; rfl

theorem matT_matMul {m k n : Nat} (A : Mat R m k) (B : Mat R k n) :
    matT (matMul A B) = matMul (matT B) (matT A) := by
  funext i j
  unfold matT matMul
  exact finSum_congr (fun t => CommRing.mul_comm (A j t) (B t i))

theorem frobSq_matT {m n : Nat} (A : Mat R m n) : frobSq (matT A) = frobSq A := by
  unfold frobSq matT
  exact finSum_comm (fun i j => rmul (A j i) (A j i))

theorem frobSq_eq_sum_col_normSq {m n : Nat} (A : Mat R m n) :
    frobSq A = finSum n (fun j => normSq (fun i => A i j)) := by
  unfold frobSq normSq dot
  exact finSum_comm (fun i j => rmul (A i j) (A i j))

/-! ## Theorem 1: Orthogonal Complement & Mutual Orthogonality -/

theorem proj_compl_mul_zero {n : Nat} {P : Mat R n n} (hP : IsOrthoProj P) :
    matMul P (complProj P) = matZero n n := by
  unfold complProj
  rw [matMul_sub_right, matMul_id_right, hP.1, matSub_self]

theorem compl_proj_mul_zero {n : Nat} {P : Mat R n n} (hP : IsOrthoProj P) :
    matMul (complProj P) P = matZero n n := by
  unfold complProj
  rw [matMul_sub_left, matMul_id_left, hP.1, matSub_self]

theorem compl_is_ortho_proj {n : Nat} {P : Mat R n n} (hP : IsOrthoProj P) :
    IsOrthoProj (complProj P) := by
  constructor
  · unfold complProj
    rw [matMul_sub_left, matMul_id_left, matMul_sub_right, matMul_id_right, hP.1, matSub_self, matSub_zero]
  · unfold complProj
    rw [matT_sub, matT_id, hP.2]

theorem proj_compl_dot_zero {n : Nat} {P : Mat R n n} (hP : IsOrthoProj P) (x y : Vec R n) :
    dot (matVec P x) (matVec (complProj P) y) = r0 := by
  rw [dot_matVec_adj, ← matVec_matMul, (compl_is_ortho_proj hP).2, compl_proj_mul_zero hP, matVec_zero]
  rw [dot_comm, dot_zero_right]

/-! ## Theorem 2: Exact Pythagorean Vector Energy Decomposition -/

theorem vec_decomp_proj {n : Nat} (P : Mat R n n) (x : Vec R n) :
    x = vecAdd (matVec P x) (matVec (complProj P) x) := by
  funext i
  unfold complProj vecAdd matVec
  rw [← finSum_add]
  have h : finSum n (fun j => radd (rmul (P i j) (x j)) (rmul (matSub (matId n) P i j) (x j))) =
           finSum n (fun j => rmul (matId n i j) (x j)) := by
    apply finSum_congr
    intro j
    rw [← right_distrib]
    unfold matSub
    have hsum : radd (P i j) (rsub (matId n i j) (P i j)) = matId n i j := by
      rw [CommRing.add_comm]
      exact sub_add_cancel (matId n i j) (P i j)
    rw [hsum]
  rw [h]
  exact (congrFun (matVec_id x) i).symm

theorem ortho_pythagoras {n : Nat} {P : Mat R n n} (hP : IsOrthoProj P) (x : Vec R n) :
    normSq x = radd (normSq (matVec P x)) (normSq (matVec (complProj P) x)) := by
  unfold normSq
  have hx := vec_decomp_proj P x
  calc
    dot x x = dot (vecAdd (matVec P x) (matVec (complProj P) x))
                  (vecAdd (matVec P x) (matVec (complProj P) x)) := by
      conv => lhs; rw [hx]
    _ = radd (radd (dot (matVec P x) (matVec P x)) (dot (matVec P x) (matVec (complProj P) x)))
             (radd (dot (matVec (complProj P) x) (matVec P x))
                   (dot (matVec (complProj P) x) (matVec (complProj P) x))) := by
      rw [dot_add_left, dot_add_right, dot_add_right]
    _ = radd (dot (matVec P x) (matVec P x))
             (dot (matVec (complProj P) x) (matVec (complProj P) x)) := by
      have h1 : dot (matVec P x) (matVec (complProj P) x) = r0 := proj_compl_dot_zero hP x x
      have h2 : dot (matVec (complProj P) x) (matVec P x) = r0 := by rw [dot_comm, h1]
      rw [h1, h2, add_zero, CommRing.zero_add]

/-! ## Theorem 3: Exact Benign-Subspace Preservation (`P_B ((I - P_T) x) = P_B x`) -/

theorem benign_subspace_preservation {n : Nat} {P_B P_T : Mat R n n}
    (hOrtho : matMul P_B P_T = matZero n n) (x : Vec R n) :
    matVec P_B (matVec (complProj P_T) x) = matVec P_B x := by
  rw [← matVec_matMul]
  unfold complProj
  rw [matMul_sub_right, matMul_id_right, hOrtho, matSub_zero]

theorem benign_vector_fixed {n : Nat} {P_B P_T : Mat R n n}
    (hOrtho : matMul P_B P_T = matZero n n)
    (hT_sym : matT P_T = P_T) (hB_sym : matT P_B = P_B)
    {x : Vec R n} (hx : matVec P_B x = x) :
    matVec (complProj P_T) x = x := by
  have hTB : matMul P_T P_B = matZero n n := by
    have h1 := congrArg matT hOrtho
    rw [matT_matMul, hT_sym, hB_sym] at h1
    rw [h1]
    funext i j; rfl
  rw [← hx, ← matVec_matMul]
  unfold complProj
  rw [matMul_sub_left, matMul_id_left, hTB, matSub_zero, hx]

/-! ## Theorem 4: Exact Bilateral LoRA Subspace Excision & Annihilation -/

/-- Bilateral LoRA factor excision: `B_san = P_Y * B`, `A_san = A * P_X`. -/
def loraExciseB {d_out r : Nat} (P_Y : Mat R d_out d_out) (B : Mat R d_out r) : Mat R d_out r :=
  matMul P_Y B

def loraExciseA {r d_in : Nat} (A : Mat R r d_in) (P_X : Mat R d_in d_in) : Mat R r d_in :=
  matMul A P_X

/-- 4a. Modifying ONLY the rank-r LoRA adapters `(A, B)` equals exact full bilateral projection! -/
theorem lora_excision_factor_equiv {d_out r d_in : Nat}
    (P_Y : Mat R d_out d_out) (P_X : Mat R d_in d_in)
    (B : Mat R d_out r) (A : Mat R r d_in) :
    matMul (loraExciseB P_Y B) (loraExciseA A P_X) = matMul P_Y (matMul (matMul B A) P_X) := by
  unfold loraExciseB loraExciseA
  rw [matMul_assoc, matMul_assoc]

/-- 4b. Exact Benign Input/Output Preservation with base weights `W_0` untouched! -/
theorem lora_benign_exact_preservation {d_out r d_in : Nat}
    (W0 : Mat R d_out d_in) (B : Mat R d_out r) (A : Mat R r d_in)
    (P_Y : Mat R d_out d_out) (P_X : Mat R d_in d_in)
    (x : Vec R d_in)
    (hx_ben : matVec P_X x = x)
    (hy_ben : matVec P_Y (matVec (matMul B A) x) = matVec (matMul B A) x) :
    matVec (matAdd W0 (matMul (loraExciseB P_Y B) (loraExciseA A P_X))) x =
    matVec (matAdd W0 (matMul B A)) x := by
  rw [lora_excision_factor_equiv, matVec_add, matVec_add, matVec_matMul, matVec_matMul, hx_ben, hy_ben]

/-- 4c. Exact Dormant Trojan Output Annihilation: zero projection onto any `v ⊥ span(P_Y)`! -/
theorem lora_trojan_output_annihilation {d_out r d_in : Nat}
    (B : Mat R d_out r) (A : Mat R r d_in)
    (P_Y : Mat R d_out d_out) (hPY : IsOrthoProj P_Y) (P_X : Mat R d_in d_in)
    (v : Vec R d_out) (hv_dormant : matVec P_Y v = vecZero d_out)
    (x : Vec R d_in) :
    dot v (matVec (matMul (loraExciseB P_Y B) (loraExciseA A P_X)) x) = r0 := by
  rw [lora_excision_factor_equiv, matVec_matMul, dot_matVec_adj, hPY.2, hv_dormant, dot_comm, dot_zero_right]

/-- 4d. Exact Dormant Trigger Input Annihilation: zero output on any `u ⊥ span(P_X)`! -/
theorem lora_trojan_input_annihilation {d_out r d_in : Nat}
    (B : Mat R d_out r) (A : Mat R r d_in)
    (P_Y : Mat R d_out d_out) (P_X : Mat R d_in d_in)
    (u : Vec R d_in) (hu_dormant : matVec P_X u = vecZero d_in) :
    matVec (matMul (loraExciseB P_Y B) (loraExciseA A P_X)) u = vecZero d_out := by
  rw [lora_excision_factor_equiv, matVec_matMul, matVec_matMul, hu_dormant,
      matVec_matZero_vec, matVec_matZero_vec]

/-! ## Theorem 5: Exact Frobenius Energy Decomposition & Excision Monotonicity -/

theorem frob_left_energy_decomposition {m n : Nat} {P : Mat R m m} (hP : IsOrthoProj P)
    (W : Mat R m n) :
    frobSq W = radd (frobSq (matMul P W)) (frobSq (matMul (complProj P) W)) := by
  rw [frobSq_eq_sum_col_normSq W,
      frobSq_eq_sum_col_normSq (matMul P W),
      frobSq_eq_sum_col_normSq (matMul (complProj P) W),
      ← finSum_add]
  apply finSum_congr
  intro j
  exact ortho_pythagoras hP (fun i => W i j)

theorem frob_right_energy_decomposition {m n : Nat} {P : Mat R n n} (hP : IsOrthoProj P)
    (W : Mat R m n) :
    frobSq W = radd (frobSq (matMul W P)) (frobSq (matMul W (complProj P))) := by
  have h1 := frob_left_energy_decomposition hP (matT W)
  rw [frobSq_matT] at h1
  have h2 : matMul P (matT W) = matT (matMul W P) := by
    rw [matT_matMul, hP.2]
  have h3 : matMul (complProj P) (matT W) = matT (matMul W (complProj P)) := by
    rw [matT_matMul, (compl_is_ortho_proj hP).2]
  rw [h2, h3, frobSq_matT, frobSq_matT] at h1
  exact h1

/-! ## Theorem 6: Trigger-Free Dormant Energy Detector Soundness (Adaptive-Stealth Immune!) -/

/-- Trigger-free Dormant Output Energy: `E_dorm(W, P_Y) = ||(I - P_Y) W||_F^2`. -/
def dormantEnergy {m n : Nat} (P_Y : Mat R m m) (W : Mat R m n) : R :=
  frobSq (matMul (complProj P_Y) W)

theorem frobSq_zero (m n : Nat) : frobSq (matZero m n : Mat R m n) = r0 := by
  unfold frobSq matZero
  have hinner : ∀ _ : Fin m, finSum n (fun _ => rmul (r0 : R) (r0 : R)) = r0 := fun _ => by
    rw [finSum_congr (fun _ => zero_mul r0)]
    exact finSum_zero n
  rw [finSum_congr hinner]
  exact finSum_zero m

/-- 6a. Clean adapter lying inside the benign output subspace has EXACTLY ZERO dormant energy. -/
theorem dormant_detector_clean_zero {m n : Nat} {P_Y : Mat R m m}
    (W_clean : Mat R m n) (hClean : matMul P_Y W_clean = W_clean) :
    dormantEnergy P_Y W_clean = r0 := by
  unfold dormantEnergy complProj
  rw [matMul_sub_left, matMul_id_left, hClean, matSub_self]
  exact frobSq_zero m n

/-- 6b. Exact Payload Energy Recovery (EVEN under Type C Adaptive Stealth Frobenius Matching!):
    If `W_troj = W_ben + W_pay` with `P_Y W_ben = W_ben` and `P_Y W_pay = 0`, then
    `dormantEnergy P_Y W_troj = frobSq W_pay` identically, regardless of `frobSq W_troj`! -/
theorem dormant_detector_adaptive_stealth_exact {m n : Nat} {P_Y : Mat R m m}
    (W_ben W_pay : Mat R m n)
    (hBen : matMul P_Y W_ben = W_ben)
    (hPay : matMul P_Y W_pay = matZero m n) :
    dormantEnergy P_Y (matAdd W_ben W_pay) = frobSq W_pay := by
  unfold dormantEnergy complProj
  rw [matMul_add_right, matMul_sub_left, matMul_id_left, hBen, matSub_self,
      matAdd_zero_left, matMul_sub_left, matMul_id_left, hPay, matSub_zero]

end LinAlg

/-! ## Theorem 7: Ordered-Ring Monotonicity & Cosine-Alignment Trigger Attenuation Bounds -/

section OrderedBounds

variable {R : Type} [OrderedCommRing R]

theorem normSq_nonneg {n : Nat} (v : Vec R n) : OrderedCommRing.le r0 (normSq v) :=
  finSum_nonneg (fun i => OrderedCommRing.sq_nonneg (v i))

theorem frobSq_nonneg {m n : Nat} (A : Mat R m n) : OrderedCommRing.le r0 (frobSq A) :=
  finSum_nonneg (fun i => finSum_nonneg (fun j => OrderedCommRing.sq_nonneg (A i j)))

/-- Exact Frobenius monotonicity under surgical excision: `||P_Y W||_F^2 ≤ ||W||_F^2`. -/
theorem frob_excision_monotone {m n : Nat} {P : Mat R m m} (hP : IsOrthoProj P) (W : Mat R m n) :
    OrderedCommRing.le (frobSq (matMul P W)) (frobSq W) := by
  rw [frob_left_energy_decomposition hP W]
  have hnonneg : OrderedCommRing.le r0 (frobSq (matMul (complProj P) W)) :=
    frobSq_nonneg _
  have h := OrderedCommRing.add_le_add_left r0 (frobSq (matMul (complProj P) W)) (frobSq (matMul P W)) hnonneg
  rw [add_zero] at h
  exact h

/-- Exact Trigger-Mode Energy Attenuation Bound:
    If the excised subspace `P_T` captures at least `alpha * ||t||^2` of the trigger vector's
    energy (`cos^2(theta) ≥ alpha`), then post-excision residual trigger energy is bounded by
    `||(I - P_T) t||^2 ≤ (1 - alpha) * ||t||^2`! -/
theorem trigger_attenuation_bound {n : Nat} {P_T : Mat R n n} (hP : IsOrthoProj P_T)
    (t : Vec R n) (alpha : R)
    (hAlign : OrderedCommRing.le (rmul alpha (normSq t)) (normSq (matVec P_T t))) :
    OrderedCommRing.le (normSq (matVec (complProj P_T) t)) (rmul (rsub r1 alpha) (normSq t)) := by
  have hpyth := ortho_pythagoras hP t
  have hres : normSq (matVec (complProj P_T) t) = rsub (normSq t) (normSq (matVec P_T t)) := by
    rw [hpyth, CommRing.add_comm (normSq (matVec P_T t)), add_sub_cancel]
  have hneg := OrderedCommRing.neg_le_neg _ _ hAlign
  have hadd := OrderedCommRing.add_le_add_left _ _ (normSq t) hneg
  have hrhs : rsub (normSq t) (rmul alpha (normSq t)) = rmul (rsub r1 alpha) (normSq t) := by
    rw [sub_mul, CommRing.one_mul]
  rw [hres, ← hrhs]
  exact hadd

end OrderedBounds

/-! ## Concrete Instantiation on `Int` (Constructive Witness, Standard Axioms Only) -/

theorem int_sq_nonneg (a : Int) : 0 ≤ Int.mul a a := by
  cases a with
  | ofNat n =>
    change 0 ≤ Int.ofNat n * Int.ofNat n
    exact Int.mul_nonneg (Int.natCast_nonneg n) (Int.natCast_nonneg n)
  | negSucc n =>
    have h : Int.mul (Int.negSucc n) (Int.negSucc n) = Int.ofNat ((n + 1) * (n + 1)) := by
      exact Int.negSucc_mul_negSucc n n
    rw [h]
    exact Int.natCast_nonneg _

instance : CommRing Int where
  zero := 0
  one := 1
  add := Int.add
  neg := Int.neg
  mul := Int.mul
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  add_left_neg := Int.add_left_neg
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  left_distrib := Int.mul_add

instance : OrderedCommRing Int where
  le := (· ≤ ·)
  le_refl := Int.le_refl
  le_trans := fun _ _ _ => Int.le_trans
  add_le_add_left := fun _ _ c h => Int.add_le_add_left h c
  add_le_add_right := fun _ _ c h => Int.add_le_add_right h c
  neg_le_neg := fun _ _ h => Int.neg_le_neg h
  sq_nonneg := int_sq_nonneg

/-- Concrete integer-scaled cosine attenuation corollary: if `q * ||P_T t||^2 ≥ p * ||t||^2`,
    then `q * ||(I - P_T) t||^2 ≤ (q - p) * ||t||^2`! -/
theorem trigger_attenuation_int_ratio {n : Nat} {P_T : Mat Int n n} (hP : IsOrthoProj P_T)
    (t : Vec Int n) (p q : Int)
    (hAlign : p * normSq t ≤ q * normSq (matVec P_T t)) :
    q * normSq (matVec (complProj P_T) t) ≤ (q - p) * normSq t := by
  have hpyth : normSq t = normSq (matVec P_T t) + normSq (matVec (complProj P_T) t) :=
    ortho_pythagoras hP t
  have hmul : q * normSq t = q * normSq (matVec P_T t) + q * normSq (matVec (complProj P_T) t) := by
    rw [hpyth, Int.mul_add]
  have hsub : (q - p) * normSq t = q * normSq t - p * normSq t := Int.sub_mul q p (normSq t)
  omega

end TrojanFirewall

#print axioms TrojanFirewall.compl_is_ortho_proj
#print axioms TrojanFirewall.ortho_pythagoras
#print axioms TrojanFirewall.benign_subspace_preservation
#print axioms TrojanFirewall.benign_vector_fixed
#print axioms TrojanFirewall.lora_excision_factor_equiv
#print axioms TrojanFirewall.lora_benign_exact_preservation
#print axioms TrojanFirewall.lora_trojan_output_annihilation
#print axioms TrojanFirewall.lora_trojan_input_annihilation
#print axioms TrojanFirewall.frob_left_energy_decomposition
#print axioms TrojanFirewall.frob_right_energy_decomposition
#print axioms TrojanFirewall.dormant_detector_clean_zero
#print axioms TrojanFirewall.dormant_detector_adaptive_stealth_exact
#print axioms TrojanFirewall.frob_excision_monotone
#print axioms TrojanFirewall.trigger_attenuation_bound
#print axioms TrojanFirewall.trigger_attenuation_int_ratio
