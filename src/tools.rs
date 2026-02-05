use anyhow::Result;
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub trait Tool {
    fn name(&self) -> String;
    fn description(&self) -> String;
    fn schema(&self) -> Value;
    fn execute(&self, args: Value) -> Result<String>;
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalculatorArgs {
    /// The operation to perform: "mul", "avg", "sum", "sub", "pow"
    pub op: String,
    /// For "mul", "sub"
    pub a: Option<f64>,
    pub b: Option<f64>,
    /// For "avg", "sum"
    pub vals: Option<Vec<f64>>,
}

pub struct Calculator;

impl Tool for Calculator {
    fn name(&self) -> String {
        "calculator".to_string()
    }

    fn description(&self) -> String {
        "Perform basic math operations like multiplication, subtraction, summation, power and averaging."
            .to_string()
    }

    fn schema(&self) -> Value {
        serde_json::to_value(schema_for!(CalculatorArgs)).unwrap()
    }

    fn execute(&self, args: Value) -> Result<String> {
        let args: CalculatorArgs = serde_json::from_value(args)?;
        match args.op.as_str() {
            "mul" => {
                let a = args.a.ok_or(anyhow::anyhow!("Missing arg 'a' for mul"))?;
                let b = args.b.ok_or(anyhow::anyhow!("Missing arg 'b' for mul"))?;
                Ok((a * b).to_string())
            }
            "sub" => {
                let a = args.a.ok_or(anyhow::anyhow!("Missing arg 'a' for sub"))?;
                let b = args.b.ok_or(anyhow::anyhow!("Missing arg 'b' for sub"))?;
                Ok((a - b).to_string())
            }
            "sum" => {
                let vals = args.vals.ok_or(anyhow::anyhow!("Missing 'vals' for sum"))?;
                Ok(vals.iter().sum::<f64>().to_string())
            }
            "avg" => {
                let vals = args.vals.ok_or(anyhow::anyhow!("Missing 'vals' for avg"))?;
                if vals.is_empty() {
                    return Ok("0".to_string());
                }
                Ok((vals.iter().sum::<f64>() / vals.len() as f64).to_string())
            }
            "pow" => {
                let a = args.a.ok_or(anyhow::anyhow!("Missing arg 'a' for pow"))?;
                let b = args.b.ok_or(anyhow::anyhow!("Missing arg 'b' for pow"))?;
                Ok((a.powi(b as i32)).to_string())
            }
            _ => Err(anyhow::anyhow!("Unknown calculator operation: {}", args.op)),
        }
    }
}

pub struct Clock;

impl Tool for Clock {
    fn name(&self) -> String {
        "clock".to_string()
    }

    fn description(&self) -> String {
        "Retrieve the current system time and date.".to_string()
    }

    fn schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        })
    }

    fn execute(&self, _args: Value) -> Result<String> {
        use chrono::Local;
        Ok(Local::now().to_rfc3339())
    }
}

pub struct ToolRegistry {
    pub tools: Vec<Box<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self {
            tools: vec![Box::new(Calculator), Box::new(Clock)],
        }
    }

    pub fn get_system_prompt(&self) -> String {
        let mut prompt = "You are a helpful assistant with access to these tools:\n\n".to_string();
        for tool in &self.tools {
            let schema = serde_json::to_string(&tool.schema()).unwrap();
            prompt.push_str(&format!(
                "ID: {}\nDescription: {}\nSchema: {}\n\n",
                tool.name(),
                tool.description(),
                schema
            ));
        }
        prompt.push_str("To use a tool, write exactly: <call:tool_id>{\"arg\": \"val\"}</call>\n");
        prompt.push_str("Example:\nUser: What is 5 * 10?\nAssistant: <thought>I will multiply these numbers.</thought><call:calculator>{\"op\": \"mul\", \"a\": 5, \"b\": 10}</call>\n");
        prompt
    }

    pub fn execute(&self, name: &str, args_json: &str) -> Result<String> {
        let tool = self
            .tools
            .iter()
            .find(|t| t.name() == name)
            .ok_or(anyhow::anyhow!("Tool not found: {}", name))?;
        let args: Value = serde_json::from_str(args_json)?;
        tool.execute(args)
    }
}
