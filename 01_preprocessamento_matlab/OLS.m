function [r, beta] = OLS(x, y, contFl)
% OLS Estima uma reta de regressão linear via Mínimos Quadrados (MMQ — Algoritmo 1 da dissertação).
%
% Entradas:
%   x      - vetor de índices/tempos locais do bloco (coluna)
%   y      - vetor de amostras do sinal EDA no bloco (já descontado de `alpha` se contFl == 1)
%   contFl - 0 para o 1º bloco (estima intercepto e inclinação: y = b + a*x);
%            1 para blocos seguintes (força continuidade passando pela origem local: y = a*x)
%
% Saídas:
%   r    - reta estimada para a componente tônica no bloco
%   beta - coeficientes estimados [intercepto; inclinacao] (contFl=0) ou [inclinacao] (contFl=1)

if contFl == 0
    X = [ones(length(x), 1), x];
    beta = (X' * X) \ (X' * y);
    r = (beta(1) + beta(2) * (1:length(y)));
elseif contFl == 1
    X = x;
    beta = (X' * X) \ (X' * y);
    r = (beta * (1:length(y)));
else
    error('OLS: contFl deve ser 0 (primeiro bloco) ou 1 (blocos subsequentes).');
end
end
