% Base de conocimiento en Prolog para practicar hechos, reglas e inferencia.
% Objetivo: demostrar si a John le gustan los cacahuates y si son comida.
%
% Uso sugerido en SWI-Prolog:
%   consult('bill.pl').
%   gusta(cacahuates, john).
%   comida(cacahuates).
%
%(tomado del libro: Inteligencia Artificial, Rich y Knight).
%a.	A John le gusta toda clase de comida.
%b.	Las manzanas son comida.
%c.	El pollo es comida.
%d.	Cualquier cosa que uno coma y no le mate es comida.
%e.	Bill come cacahuates y aún está vivo.
%f.	Sue come todo lo que come Bill.

%Demuestre si a John le gustan los cacahuates
%  gusta(cacahuates,john).
%Demuestre si los cacahuates son comida
%  comida(cacahuates).

%%%%HECHOS
comida(manzana).
comida(pollo).
come(bill,cacahuates).
vivo(bill).
puede(dios,X).

%%%%REGLAS
gusta(X,john):-comida(X).
comida(X):-come(Y,X),
          vivo(Y).
come(sue,X):-come(bill,X).
puede_crear(dios,X):-comida(X).

