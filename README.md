# Exportacao ATTUNet para ONNX

Este repositório reúne o código e os artefatos usados para carregar um modelo ATTUNet treinado em PyTorch e exportá-lo para o formato ONNX, com apoio de um notebook de conversão e validação.

## Estrutura

- `conversor_modelo.ipynb`: notebook principal de carregamento, exportação e validação.
- `unet/`: implementação da arquitetura ATTUNet/UNet com mecanismos de atenção.
- `model/`: pesos treinados do modelo.
- `inputs/`: imagens de exemplo para teste.
- `outputs/`: arquivos gerados durante as execuções.

## Requisitos

Instale as dependências com:

```bash
pip install -r requirements.txt
```

## Fluxo básico

1. Abra o notebook `conversor_modelo.ipynb`.
2. Carregue os pesos em `model/`.
3. Execute as etapas de exportação para ONNX.
4. Valide a inferência comparando PyTorch e ONNX com as imagens em `inputs/`.

## Observações

- A pasta `outputs/` é destinada a resultados gerados localmente.
- O arquivo ONNX exportado é tratado como artefato gerado e não entra no versionamento por padrão.
