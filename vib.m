[X, y ] = load;
X = X';
y = y';
%%

softmax( [0, 0, 1; 0, 1, 0] )

%%

function Sx = sample_empirical(X, N)
Dx = size(X, 2);    
Si = int16(round(rand( N, 1 ) * (Dx-1)))+1;
Sx = X(Si, :);
end

function Sz = sample_encoder(Sx, encoderNet, N)
uz = forward( encoderNet, Sx );
sigma = 2;
z = randn(N, 1);
Sz = z * sigma + uz;
end

function Sy = sample_decoder(Sz, decoderNet, N)
yprobs = softmax(forward( decoderNet, Sz )');
Sy = mnrnd(1, yprobs, N);
end

function Sxzy = sample_joint( X, xdim, zdim, ydim, encoderNet, decoderNet, N )
    Sxzy = zeros(N, xdim + zdim + ydim );
    for i=1:N
        sx = sample_empirical(X, 1);
        sz = sample_encoder(sx, encoderNet, 1);
        sy = sample_decoder( sz, decoderNet, 1 );
        Sxzy(i, :) = [sx, sz,  sy];
    end
end