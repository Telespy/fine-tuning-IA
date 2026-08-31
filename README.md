
# 🎓 Fine-Tuning Qwen2.5 7B para Revisão Acadêmica (Unsloth + QLoRA + GGUF)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
[![Unsloth](https://img.shields.io/badge/Aceleração-Unsloth_2x-blue.svg)](https://github.com/unslothai/unsloth)
[![Model](https://img.shields.io/badge/Modelo-Qwen2.5--7B--Instruct-orange.svg)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

Este repositório contém o pipeline completo para **Fine-Tuning de LLMs** (usando o **Qwen2.5 7B Instruct**) focado na **correção rigorosa e aprimoramento de textos acadêmicos** no padrão ABNT/APA.

O projeto utiliza **Unsloth** e **QLoRA (4-bit)** para reduzir dramaticamente o consumo de VRAM e acelerar o treinamento no **Google Colab (GPU T4 gratuita)**, seguido da conversão e quantização nativa para **GGUF (`q4_k_m`)** para execução local ultraleve via **Ollama** ou **LM Studio**.

---

## ⚡ Recursos e Destaques

- **Baixo Consumo de VRAM**: Treinamento de um modelo de 7B em GPUs com 8GB a 16GB de VRAM (Google Colab T4 / GPUs RTX).
- **Aceleração Unsloth**: Treinamento até 2-5x mais rápido e consumo de memória reduzido em até 80%.
- **Saída Focada em Texto Corrigido**: Modelo ajustado para aplicar norma culta, tom formal impessoal (voz passiva sintética) e conectivos acadêmicos.
- **Exportação GGUF Nativa**: Quantização direta em 4-bit (`q4_k_m`) sem necessidade de compilar o `llama.cpp` manualmente.
- **Pronto para Ollama**: Execução local sem dependência de APIs pagas.

---

## 🛠️ Tecnologias Utilizadas

- **Base Model**: `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`
- **Aceleração & PEFT**: [Unsloth](https://github.com/unslothai/unsloth) + QLoRA (BitsAndBytes 4-bit)
- **Treinador**: Hugging Face `TRL` (`SFTTrainer`) + `Transformers` + `Accelerate`
- **Quantização**: GGUF (`q4_k_m`)
- **Inferência Local**: Ollama / LM Studio

---

## 📋 Estrutura do Código no Colab

### 1. Instalação e Verificação da GPU CUDA

```python
# Instalação do Unsloth mantendo a versão CUDA do PyTorch
!pip install unsloth bitsandbytes accelerate peft trl datasets sentencepiece protobuf

import torch
if torch.cuda.is_available():
    print("✅ GPU detectada:", torch.cuda.get_device_name(0))
    print("✅ CUDA está ativo e pronto para o treinamento!")
else:
    print("❌ ERRO: Nenhuma GPU foi detectada.")
    print("👉 Por favor, vá no menu do Colab: Ambiente de execução > Alterar tipo de ambiente de execução > Selecione 'GPU T4' e salve.")
```

---

### 2. Carregamento do Modelo Base em 4-bit & Configuração QLoRA

```python
from unsloth import FastLanguageModel
import torch

max_seq_length = 2048
dtype = None
load_in_4bit = True

# Carregar modelo e tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

# Configurar QLoRA
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

print("Modelo carregado com sucesso!")
```

---

### 3. Formatação de Prompts & Treinamento (`SFTTrainer`)

```python
from unsloth.chat_templates import get_chat_template
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

tokenizer = get_chat_template(
    tokenizer,
    chat_template = "qwen-2.5",
)

def format_prompts(examples):
    convos = examples["messages"]
    texts = [tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False) for convo in convos]
    return { "text": texts }

dataset = load_dataset("json", data_files={"train": "academic_dataset.json"}, split="train")
dataset = dataset.map(format_prompts, batched=True)

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 60, # Ajuste conforme a quantidade de exemplos no seu dataset real
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
    ),
)

trainer_stats = trainer.train()
print("Treinamento concluído!")
```

---

### 4. Exportação para Formato GGUF 4-bit (`q4_k_m`)

```python
model.save_pretrained_gguf(
    "qwen2.5-7b-academic-gguf",
    tokenizer,
    quantization_method = "q4_k_m"
)
print("Modelo GGUF criado!")
```

---

## 💻 Executando o Modelo Localmente com Ollama

Após salvar a pasta `qwen2.5-7b-academic-gguf` gerada no Colab, crie um arquivo chamado `Modelfile` no mesmo diretório do arquivo `.gguf`:

```dockerfile
FROM ./qwen2.5-7b-academic-q4_k_m.gguf

SYSTEM """Você é um revisor sênior de textos acadêmicos. Sua função é corrigir o texto fornecido, aprimorando a gramática, a fluidez, a clareza conceitual e o vocabulário formal (padrão ABNT/APA), mantendo estritamente a intenção original do autor. Retorne APENAS o texto final corrigido, sem introduções, sem saudações, sem marcadores e sem explicações ou justificativas."""

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
```

Compile e execute no seu terminal:

```bash
# 1. Criar o modelo no Ollama
ollama create qwen2.5-academico -f Modelfile

# 2. Testar no terminal
ollama run qwen2.5-academico "Corrija: A gente analisou os dado e viu que a temperatura subiu muito rapido."
```

---

## 📄 Estrutura do Dataset (`academic_dataset.json`)

O modelo foi ajustado utilizando a estrutura de mensagens em formato de ChatML:

```json
[
  {
    "messages": [
      {
        "role": "system",
        "content": "Você é um revisor sênior de textos acadêmicos..."
      },
      {
        "role": "user",
        "content": "Corrija o seguinte trecho:\n'A gente analisou os dado e viu que a temperatura subiu muito rapido...'"
      },
      {
        "role": "assistant",
        "content": "Analisaram-se os dados e observou-se um aumento abrupto da temperatura, o que culminou na falha da reação química."
      }
    ]
  }
]
```

---

## 👤 Autor

Desenvolvido por **[Telespy](https://github.com/Telespy)**.
Se este projeto foi útil para você, considere deixar uma ⭐️ no repositório!
# fine-tuning-IA
