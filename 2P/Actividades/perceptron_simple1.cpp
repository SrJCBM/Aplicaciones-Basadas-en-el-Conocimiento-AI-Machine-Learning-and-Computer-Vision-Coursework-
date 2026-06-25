/*
  Perceptron simple en C++ para practicar aprendizaje supervisado basico.
  El programa conserva estilo de consola clasico y dependencias de Windows.
  Compilacion sugerida en Windows: g++ perceptron_simple1.cpp -o perceptron_simple1
*/

#include <windows.h>
#include <conio.h>
#include <stdlib.h>
#include <stdio.h>

// PROGRAMA QUE ENTRENA UN PERCEPTRON
// PARA LA FUNCION MAYORIA SIMPLE DE 5 ENTRADAS

main()
{
    int i, j;

    // Tenemos 32 combinaciones porque 2^5 = 32
    // Cada ejemplo tiene 6 valores:
    // X1, X2, X3, X4, X5 y X6 que sera el bias
    int ejemplos[32][6];

    // Salida deseada de cada ejemplo
    int deseada[32];

    // Vector de pesos:
    // W1, W2, W3, W4, W5 y W6 para el bias
    float peso[6];

    // Almacena la suma: X1W1 + X2W2 + ... + X6W6
    float sumaXiWi;

    int epocas, ok;
    int obtenida;

    int sumaUnos;
    int correctos;

    // =====================================================
    // GENERACION DE LOS 32 EJEMPLOS
    // =====================================================
    // Se generan todas las combinaciones binarias posibles
    // para 5 entradas.
    //
    // El bias siempre sera 1.
    //
    // La salida deseada sera:
    // 1 si hay 3 o mas unos
    // 0 si hay menos de 3 unos
    // =====================================================

    for (i = 0; i < 32; i++)
    {
        sumaUnos = 0;

        ejemplos[i][0] = (i >> 4) & 1; // X1
        ejemplos[i][1] = (i >> 3) & 1; // X2
        ejemplos[i][2] = (i >> 2) & 1; // X3
        ejemplos[i][3] = (i >> 1) & 1; // X4
        ejemplos[i][4] = i & 1;        // X5
        ejemplos[i][5] = 1;            // X6 bias

        sumaUnos = ejemplos[i][0] +
                   ejemplos[i][1] +
                   ejemplos[i][2] +
                   ejemplos[i][3] +
                   ejemplos[i][4];

        if (sumaUnos >= 3)
            deseada[i] = 1;
        else
            deseada[i] = 0;
    }

    // =====================================================
    // INICIALIZACION DE PESOS
    // =====================================================

    peso[0] = 0.0;  // W1
    peso[1] = 0.0;  // W2
    peso[2] = 0.0;  // W3
    peso[3] = 0.0;  // W4
    peso[4] = 0.0;  // W5
    peso[5] = 0.0;  // W6, peso del bias

    system("CLS");

    printf("PERCEPTRON PARA FUNCION MAYORIA SIMPLE DE 5 ENTRADAS\n");
    printf("Salida = 1 si hay 3 o mas unos\n");
    printf("Salida = 0 si hay menos de 3 unos\n\n");

    printf("Se usaran 20 ejemplos para entrenamiento\n");
    printf("y 12 ejemplos para prueba.\n\n");

    printf("Presione cualquier tecla para entrenar perceptron...");
    getch();

    epocas = 0;

    // =====================================================
    // ENTRENAMIENTO
    // =====================================================
    // Solo se usan los primeros 20 ejemplos para entrenar.
    // El entrenamiento se repite hasta que los 20 ejemplos
    // sean reconocidos correctamente.
    // =====================================================

    do
    {
        epocas++;
        ok = 0;

        printf("\n\n====================================================");
        printf("\nEPOCA: %d", epocas);
        printf("\n====================================================");

        printf("\nX1 X2 X3 X4 X5 BIAS");

        for (i = 0; i < 20; i++)
        {
            sumaXiWi = 0.0;

            printf("\n");

            // Mostrar pesos actuales
            for (j = 0; j < 6; j++)
            {
                printf(" W%d=%.2f", j + 1, peso[j]);
            }

            printf("\n");

            // Calcular la suma ponderada
            for (j = 0; j < 6; j++)
            {
                sumaXiWi = sumaXiWi + ejemplos[i][j] * peso[j];
                printf("%d  ", ejemplos[i][j]);
            }

            // Funcion de activacion escalon
            if (sumaXiWi > 0)
                obtenida = 1;
            else
                obtenida = 0;

            printf(" NET=%.2f", sumaXiWi);
            printf(" deseada: %d obtenida: %d", deseada[i], obtenida);

            // Si se equivoca, se actualizan los pesos
            if (deseada[i] != obtenida)
            {
                printf(" *");

                if (deseada[i] > obtenida)
                {
                    // Sumando el vector de entrada al vector de pesos
                    for (j = 0; j < 6; j++)
                    {
                        peso[j] = peso[j] + ejemplos[i][j];
                    }
                }
                else
                {
                    // Restando el vector de entrada al vector de pesos
                    for (j = 0; j < 6; j++)
                    {
                        peso[j] = peso[j] - ejemplos[i][j];
                    }
                }
            }
            else
            {
                ok++;
            }

        } // fin del for de los 20 ejemplos

        printf("\n\nEjemplos correctos en esta epoca: %d de 20", ok);
        printf("\nPresione cualquier tecla...");
        getch();

    } while (ok < 20);

    printf("\n\n====================================================");
    printf("\nENTRENAMIENTO FINALIZADO");
    printf("\n====================================================");

    printf("\nSE NECESITARON %d EPOCAS", epocas);

    printf("\n\nPESOS FINALES:");
    for (j = 0; j < 6; j++)
    {
        printf("\nW%d = %.2f", j + 1, peso[j]);
    }

    getch();

    // =====================================================
    // PRUEBA / VALIDACION
    // =====================================================
    // Ahora se prueban los 12 ejemplos restantes:
    // desde el ejemplo 21 hasta el 32.
    // Estos ejemplos NO participaron en el entrenamiento.
    // =====================================================

    system("CLS");

    printf("PRUEBA DEL PERCEPTRON CON LOS 12 EJEMPLOS RESTANTES\n");
    printf("====================================================\n");

    correctos = 0;

    printf("\nX1 X2 X3 X4 X5 BIAS");

    for (i = 20; i < 32; i++)
    {
        sumaXiWi = 0.0;

        printf("\n");

        for (j = 0; j < 6; j++)
        {
            sumaXiWi = sumaXiWi + ejemplos[i][j] * peso[j];
            printf("%d  ", ejemplos[i][j]);
        }

        if (sumaXiWi > 0)
            obtenida = 1;
        else
            obtenida = 0;

        printf(" NET=%.2f", sumaXiWi);
        printf(" deseada: %d obtenida: %d", deseada[i], obtenida);

        if (deseada[i] == obtenida)
        {
            printf(" correcto");
            correctos++;
        }
        else
        {
            printf(" incorrecto");
        }
    }

    printf("\n\n====================================================");
    printf("\nRESULTADO DE VALIDACION");
    printf("\n====================================================");

    printf("\nEjemplos correctos: %d de 12", correctos);
    printf("\nPrecision: %.2f %%", (correctos * 100.0) / 12);

    printf("\n\nPresione cualquier tecla para salir...");
    getch();

    return 0;
}
