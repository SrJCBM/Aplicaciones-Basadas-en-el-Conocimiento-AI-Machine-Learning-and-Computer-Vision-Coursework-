/*
  Implementacion didactica de un perceptron en C++.
  Requiere consola Windows por el uso de windows.h, conio.h y dos.h.
  Compilacion sugerida: g++ PERCEPT.CPP -o PERCEPT
*/

#include <windows.h>
#include <conio.h>
#include <stdlib.h>
#include <dos.h>
#include <stdio.h>

//PROGRAMA QUE ENTRENA UN PERCEPTRON PARA COMPUERTA LOGICA or

 main ()
{int i, j ,k;
 int ejemplos[4][3]; //matriz que contendr  4 ejemplos con respectivo bias
 int deseada[4];     //almacena salida deseada de cada ejemplo
 float peso[3];      //vector de pesos W
 float sumaXiWi;     //para almacenar incidencia externa (Net)
 int epocas,ok;
 int obtenida;       //almacenar  la salida obtenida de cada ejemplo

 //ejemplos     X1                 X2               X3(bias)       Sd
 ejemplos[0][0]=1;  ejemplos[0][1]=1; ejemplos[0][2]=1; deseada[0]=1;
 ejemplos[1][0]=1;  ejemplos[1][1]=0; ejemplos[1][2]=1; deseada[1]=0;
 ejemplos[2][0]=0;  ejemplos[2][1]=1; ejemplos[2][2]=1; deseada[2]=0;
 ejemplos[3][0]=0;  ejemplos[3][1]=0; ejemplos[3][2]=1; deseada[3]=1;

 //pesos        W1                 W2                W3
	peso[0]=0.0;       peso[1]=0.0;      peso[2]=0.0;


 system("CLS");
 printf("Presione cualquier tecla para entrenar perceptr¢n...");
 getch();
 epocas=0;


 do {
      epocas++;
      printf("\n\nepoca: %d",epocas);
      printf("\nX1  X2  X3");
      ok=0;//cuenta los ejemplos reconocidos en cada ‚poca
      for(i=0;i<4;i++) //procesa cada ‚poca (4 ejemplos)
       { sumaXiWi=0.0;
	 for(j=0;j<3;j++) printf("   W%d= %.2f",j+1,peso[j]);
	 printf("\n");
	 for(j=0;j<3;j++)
	     {
	      sumaXiWi=sumaXiWi+ejemplos[i][j]*peso[j];
	      printf("%d ",ejemplos[i][j]);
	      }
	 if(sumaXiWi>0) obtenida=1; else obtenida=0;
	 printf(" deseada: %d obtenida: %d",deseada[i],obtenida);
	 if(deseada[i]!=obtenida) //equivocacion con ejemplo i
	    {
	      //textcolor(YELLOW+BLINK);
		  printf("*");
	      if(deseada[i]>obtenida)
	      //sumando vector ejemplos al vector de pesos
		for(j=0;j<3;j++)
		   peso[j]=peso[j]+ejemplos[i][j];
	      //restando vector ejemplos del vector de pesos
	      else
		for(j=0;j<3;j++)
		   peso[j]=peso[j]-ejemplos[i][j];
	    }
	 else
	    ok++;
       } //fin de for i para cada ‚poca (4 ejemplos)
      printf("\npresione cualquier tecla...");
      getch();
    }while(ok<4); //mientras reconocidos < 4

 printf("\nSE NECESITARON %d EPOCAS",epocas);
 getch();
 //Probar con un ejemplo cualesquiera (PREDICCION)
 }
