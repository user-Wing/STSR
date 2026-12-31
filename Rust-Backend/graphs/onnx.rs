//! 只解析 ONNX 的结构和精度字段。加载会话前绑定动态维度，避免重复编译网络。
use anyhow::{Result, ensure};
use prost::Message;

#[derive(Message)]
pub struct Model {
    #[prost(message, required, tag = "7")]
    pub graph: Graph,
}

#[derive(Message)]
pub struct Graph {
    #[prost(message, repeated, tag = "1")]
    nodes: Vec<Node>,
    #[prost(message, repeated, tag = "5")]
    initializers: Vec<Weight>,
    #[prost(message, repeated, tag = "11")]
    pub inputs: Vec<Value>,
    #[prost(message, repeated, tag = "12")]
    pub outputs: Vec<Value>,
    #[prost(message, repeated, tag = "13")]
    tensors: Vec<Value>,
}

#[derive(Message)]
struct Node {
    #[prost(string, tag = "4")]
    op: String,
    #[prost(message, repeated, tag = "5")]
    attributes: Vec<Attribute>,
}

#[derive(Message)]
struct Attribute {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(int64, tag = "3")]
    integer: i64,
    #[prost(message, optional, tag = "5")]
    tensor: Option<Weight>,
    #[prost(message, optional, tag = "6")]
    graph: Option<Graph>,
}

#[derive(Message)]
struct Weight {
    #[prost(int32, tag = "2")]
    dtype: i32,
}

#[derive(Message)]
pub struct Value {
    #[prost(message, required, tag = "2")]
    pub ty: Type,
}

#[derive(Message)]
pub struct Type {
    #[prost(message, required, tag = "1")]
    pub tensor: Tensor,
}

#[derive(Message)]
pub struct Tensor {
    #[prost(int32, tag = "1")]
    pub dtype: i32,
    #[prost(message, required, tag = "2")]
    pub shape: Shape,
}

#[derive(Message)]
pub struct Shape {
    #[prost(message, repeated, tag = "1")]
    pub dims: Vec<Dim>,
}

#[derive(Message)]
pub struct Dim {
    #[prost(int64, tag = "1")]
    pub size: i64,
    #[prost(string, tag = "2")]
    pub name: String,
}

impl Graph {
    pub fn validate(&self, depth: u8) -> Result<()> {
        // 允许索引和布尔掩模，16 位档的浮点运算只接受 FP32。
        let check = |ty: i32| {
            ensure!(
                matches!(ty, 1 | 6 | 7 | 9) || (depth != 16 && ty == 10),
                "ONNX dtype {ty} is incompatible with {depth}-bit processing"
            );
            Ok(())
        };
        for v in self.inputs.iter().chain(&self.outputs).chain(&self.tensors) {
            check(v.ty.tensor.dtype)?;
        }
        for w in &self.initializers {
            check(w.dtype)?;
        }
        for n in &self.nodes {
            ensure!(
                !n.op.starts_with("QLinear")
                    && !n.op.contains("Quantize")
                    && !n.op.contains("Dequantize"),
                "Quantized ONNX nodes are unsupported"
            );
            for a in &n.attributes {
                if n.op == "Cast" && a.name == "to" {
                    check(a.integer as i32)?;
                }
                if let Some(t) = &a.tensor {
                    // 部分模型在常量折叠前用 FP64 表示采样网格的半像素坐标。
                    if !(n.op == "Constant" && t.dtype == 11) {
                        check(t.dtype)?;
                    }
                }
                if let Some(g) = &a.graph {
                    g.validate(depth)?;
                }
            }
        }
        Ok(())
    }

    pub fn alignment(&self) -> usize {
        if self.nodes.iter().any(|n| n.op == "Softmax") {
            32
        } else if self.nodes.iter().any(|n| n.op == "SpaceToDepth") {
            2
        } else {
            1
        }
    }
}

#[test]
fn reject_low_precision_inside_float_graphs() {
    let mut graph = Graph::default();
    graph.initializers.push(Weight { dtype: 10 });
    assert!(graph.validate(12).is_ok());
    assert!(graph.validate(16).is_err());
    graph.initializers.clear();
    graph.nodes.push(Node {
        op: "Cast".into(),
        attributes: vec![Attribute {
            name: "to".into(),
            integer: 2,
            ..Default::default()
        }],
    });
    assert!(graph.validate(10).is_err());
    assert!(graph.validate(12).is_err());
    assert!(graph.validate(16).is_err());
}
