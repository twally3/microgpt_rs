#![warn(missing_debug_implementations, rust_2018_idioms, rustdoc::all)]

use std::{
    cell::{Ref, RefCell},
    rc::Rc,
};

#[derive(Debug)]
struct ValueInner {
    value: f32,
    local_grads: Vec<(usize, f32)>,
    grad: f32,
}

#[derive(Clone)]
struct Value {
    bag_inner: Rc<RefCell<BagInner>>,
    id: usize,
}

impl Value {
    fn new_value(&self, value: f32, local_grads: Vec<(usize, f32)>) -> Self {
        let v_inner = ValueInner {
            value,
            local_grads,
            grad: 0.,
        };
        let v = Self {
            bag_inner: Rc::clone(&self.bag_inner),
            id: { self.bag_inner.borrow().bag.len() },
        };
        self.bag_inner.borrow_mut().bag.push(v_inner);
        v
    }
}

impl std::ops::Add for Value {
    type Output = Value;

    fn add(self, rhs: Self) -> Self::Output {
        let (lhs_val, rhs_val) = {
            let bag = &self.bag_inner.borrow().bag;
            (bag[self.id].value, bag[rhs.id].value)
        };
        self.new_value(lhs_val + rhs_val, vec![(self.id, 1.), (rhs.id, 1.)])
    }
}

impl std::ops::Mul for Value {
    type Output = Value;

    fn mul(self, rhs: Self) -> Self::Output {
        let (lhs_val, rhs_val) = {
            let bag = &self.bag_inner.borrow().bag;
            (bag[self.id].value, bag[rhs.id].value)
        };
        self.new_value(
            lhs_val * rhs_val,
            vec![(self.id, rhs_val), (rhs.id, lhs_val)],
        )
    }
}

impl std::fmt::Debug for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        #[allow(unused)]
        #[derive(Debug)]
        struct Value<'a> {
            id: &'a usize,
            value: &'a f32,
            local_grads: &'a Vec<(usize, f32)>,
            grad: &'a f32,
        }

        let Self { bag_inner: _, id } = self;

        let ValueInner {
            value,
            local_grads,
            grad,
        } = &self.bag_inner.borrow().bag[self.id];

        std::fmt::Debug::fmt(
            &Value {
                id,
                value,
                local_grads,
                grad,
            },
            f,
        )
    }
}

#[derive(Debug)]
struct BagInner {
    bag: Vec<ValueInner>,
}

#[derive(Debug)]
struct Bag {
    inner: Rc<RefCell<BagInner>>,
}

impl Bag {
    fn new() -> Self {
        Self {
            inner: Rc::new(RefCell::new(BagInner { bag: vec![] })),
        }
    }

    fn new_value(&self, value: f32) -> Value {
        let v_inner = ValueInner {
            value,
            local_grads: vec![],
            grad: 0.,
        };

        let v = Value {
            bag_inner: Rc::clone(&self.inner),
            id: self.inner.borrow().bag.len(),
        };

        self.inner.borrow_mut().bag.push(v_inner);

        v
    }

    fn get(&self, value: &Value) -> Ref<'_, ValueInner> {
        Ref::map(self.inner.borrow(), |inner| &inner.bag[value.id])
    }

    fn backwards(&self) {
        let mut inner = self.inner.borrow_mut();
        let len = inner.bag.len();
        inner.bag[len - 1].grad = 1.0;
        drop(inner);

        for i in (0..len).rev() {
            let local_grads = { self.inner.borrow().bag[i].local_grads.clone() };
            for (child_id, local_grad) in local_grads {
                let dx = { self.inner.borrow().bag[i].grad * local_grad };
                self.inner.borrow_mut().bag[child_id].grad += dx;
            }
        }
    }
}

fn main() {
    let bag = Bag::new();
    let a = bag.new_value(2.0);
    let b = bag.new_value(3.0);

    let f = (a + b.clone()) * b;
    dbg!(&f);

    let f_inner = bag.get(&f);
    dbg!(f_inner);

    dbg!(&bag);

    bag.backwards();

    dbg!(&bag);
}
