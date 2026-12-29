function [r beta] = OLS(x,y, contFl)

disp('AQUI')

if contFl == 0
    X = [ones(length(x),1) x];
    beta = inv(X'*X)*(X'*y);
    for i = 1:length(y)
        r(i) = beta(1) + beta(2)*i;
    end
    
elseif contFl == 1
    X = [x];
    beta = inv(X'*X)*(X'*y);
    for i = 1:length(y)
        r(i) = beta*i;
    end
end
beta
% pause
end